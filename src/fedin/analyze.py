"""R4–R6: analyze saved CSVs only; no training or SVM."""
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC))
import argparse
from fedin.analysis.statistics import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=SRC/'fedin'/'results')
    parser.add_argument('--out',type=Path,default=SRC/'fedin'/'analysis_results')
    args=parser.parse_args()
    analyze(args.results,args.out)


if __name__=='__main__':
    main()
