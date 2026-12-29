use bytes::{BufMut, BytesMut};
use kestrel_proto::{
    decode_frame, encode_frame, FrameDecoder, GatewayToWorker, ProtocolError, MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
};

#[test]
fn roundtrip_split_and_sticky_frames() {
    let m1 = GatewayToWorker::Hello {
        protocol_version: PROTOCOL_VERSION,
        conn_gen: 7,
    };
    let m2 = GatewayToWorker::Ack {
        conn_gen: 7,
        request_id: "req-1".into(),
        ack_seq: 3,
    };
    let mut wire = encode_frame(&m1).unwrap();
    wire.extend_from_slice(&encode_frame(&m2).unwrap());

    let mut decoder = FrameDecoder::new();
    // Feed 3 bytes at a time to exercise split header & payload boundaries.
    let mut decoded = Vec::new();
    for chunk in wire.chunks(3) {
        decoder.push(chunk);
        while let Some(frame) = decoder.next_frame::<GatewayToWorker>().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, vec![m1, m2]);
}

#[test]
fn rejects_oversized_and_empty_frames() {
    let mut buf = BytesMut::new();
    buf.put_u32((MAX_FRAME_BYTES + 1) as u32);
    assert!(matches!(
        decode_frame::<GatewayToWorker>(&mut buf),
        Err(ProtocolError::FrameTooLarge(_))
    ));

    let mut empty = BytesMut::new();
    empty.put_u32(0);
    assert!(matches!(
        decode_frame::<GatewayToWorker>(&mut empty),
        Err(ProtocolError::EmptyFrame)
    ));
}
