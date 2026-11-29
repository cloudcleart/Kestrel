import pytest


pytestmark = pytest.mark.course(week=1, day=6)


@pytest.mark.skip("No unit tests for Week 1 Day 6. Use pdm run main-week1.")
def test_task_1():
    pass
