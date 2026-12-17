"""Compatibility entry for the historical R109 replay."""
from pathlib import Path
import sys

def main():
    if sys.argv[1:]==["--self-test"]:
        from metrics import self_test
        self_test()
        print("Synthetic scoring checks passed.")
        return
    path=Path(__file__).resolve().parent.parent/"round111-114"
    sys.path.insert(0,str(path))
    from verify_replay import main as verify
    if "--protocol" not in sys.argv:
        sys.argv.extend(["--protocol","r109-w512-t768-512"])
    verify()

if __name__=="__main__":
    main()
