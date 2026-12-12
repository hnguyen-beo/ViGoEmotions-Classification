"""Train E2 with frozen label embeddings and the shared Scenario 1 protocol."""
from train_paper_s1 import main


if __name__ == '__main__':
    main(semantic=True)
