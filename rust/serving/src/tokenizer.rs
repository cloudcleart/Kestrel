//! Pure-Rust chat template rendering (`minijinja`) and BPE tokenization / streaming
//! detokenization (`tokenizers`) for `kestrel-serving`.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use kestrel_proto::ChatMessage;
use minijinja::{context, Environment};
use serde_json::Value;
use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("I/O error loading tokenizer assets: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error parsing tokenizer_config.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("tokenizers error: {0}")]
    Tokenizer(String),
    #[error("chat template error: {0}")]
    Template(#[from] minijinja::Error),
    #[error("tokenizer_config.json does not define a string chat_template")]
    MissingChatTemplate,
}

/// Loaded HuggingFace tokenizer + pre-compiled Jinja2 chat template.
pub struct TokenizerEngine {
    tokenizer: Arc<Tokenizer>,
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

impl TokenizerEngine {
    /// Load `tokenizer.json` and `tokenizer_config.json` from a local model snapshot directory.
    pub fn from_dir(dir: &Path) -> Result<Arc<Self>, TokenizerError> {
        let tok_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("tokenizer_config.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        let cfg_raw = fs::read_to_string(&cfg_path)?;
        let cfg: Value = serde_json::from_str(&cfg_raw)?;
        let chat_template = cfg
            .get("chat_template")
            .and_then(|v| v.as_str())
            .ok_or(TokenizerError::MissingChatTemplate)?
            .to_string();

        let extract_token = |key: &str| -> Option<String> {
            match cfg.get(key)? {
                Value::String(s) => Some(s.clone()),
                Value::Object(obj) => obj
                    .get("content")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                _ => None,
            }
        };

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template_owned("chat".to_string(), chat_template)?;

        let engine = Self {
            tokenizer: Arc::new(tokenizer),
            env,
            bos_token: extract_token("bos_token"),
            eos_token: extract_token("eos_token"),
        };
        Ok(Arc::new(engine))
    }

    /// Render chat messages using the pre-compiled Jinja2 chat template.
    pub fn render_chat_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, TokenizerError> {
        let tmpl = self.env.get_template("chat")?;
        let rendered = tmpl.render(context! {
            messages => messages,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            bos_token => self.bos_token.as_deref().unwrap_or(""),
            eos_token => self.eos_token.as_deref().unwrap_or(""),
        })?;
        Ok(rendered)
    }

    /// Encode text into token IDs with `add_special_tokens = false`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Create a fresh per-request streaming detokenizer.
    pub fn streaming_detokenizer(&self) -> StreamingDetokenizer {
        StreamingDetokenizer {
            tokenizer: Arc::clone(&self.tokenizer),
            tokens: Vec::new(),
            prefix_offset: 0,
            read_offset: 0,
        }
    }
}

/// Incremental UTF-8-safe streaming detokenizer backed by `tokenizers::Tokenizer`.
///
/// Uses a sliding prefix window (`tokens[prefix_offset..]`) so each emitted token
/// decodes only a small constant window ($O(1)$ amortized per step) while keeping
/// preceding token context for BPE spacing and multi-byte UTF-8 assembly.
pub struct StreamingDetokenizer {
    tokenizer: Arc<Tokenizer>,
    tokens: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl StreamingDetokenizer {
    /// Append one generated token ID and return any newly completed UTF-8 text delta.
    pub fn add_token(&mut self, token_id: u32) -> String {
        self.tokens.push(token_id);
        let prefix_text = if self.read_offset > self.prefix_offset {
            match self
                .tokenizer
                .decode(&self.tokens[self.prefix_offset..self.read_offset], true)
            {
                Ok(s) => s,
                Err(_) => return String::new(),
            }
        } else {
            String::new()
        };
        let new_text = match self.tokenizer.decode(&self.tokens[self.prefix_offset..], true) {
            Ok(s) => s,
            Err(_) => return String::new(),
        };

        // Hold back trailing replacement chars produced by split multi-byte UTF-8 tokens.
        if new_text.ends_with('\u{FFFD}') {
            return String::new();
        }
        if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
            let delta = new_text[prefix_text.len()..].to_string();
            self.prefix_offset = self.read_offset;
            self.read_offset = self.tokens.len();
            return delta;
        }
        String::new()
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finalize(&mut self) -> String {
        if self.read_offset >= self.tokens.len() {
            return String::new();
        }
        let prefix_text = if self.read_offset > self.prefix_offset {
            match self
                .tokenizer
                .decode(&self.tokens[self.prefix_offset..self.read_offset], true)
            {
                Ok(s) => s,
                Err(_) => return String::new(),
            }
        } else {
            String::new()
        };
        let new_text = match self.tokenizer.decode(&self.tokens[self.prefix_offset..], true) {
            Ok(s) => s,
            Err(_) => return String::new(),
        };
        self.prefix_offset = self.read_offset;
        self.read_offset = self.tokens.len();
        if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
            new_text[prefix_text.len()..].to_string()
        } else {
            String::new()
        }
    }
}
