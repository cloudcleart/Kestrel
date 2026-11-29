import pytest


pytestmark = pytest.mark.course(week=1, day=7)


@pytest.mark.skip("No unit tests for Week 1 Day 7. Use pdm run main-week1.")
def test_task_1():
    pass
