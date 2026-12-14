"""Evaluate an E3 checkpoint using saved E, correlation and fixed threshold 0.5."""
from evaluate_paper_s1 import main


if __name__ == '__main__':
    main(correlation=True)
