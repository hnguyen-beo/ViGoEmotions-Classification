"""Train E3 with fixed label correlation and the shared Scenario 1 protocol."""
from train_paper_s1 import main


if __name__ == '__main__':
    main(correlation=True)
