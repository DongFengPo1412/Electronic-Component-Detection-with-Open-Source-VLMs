import os, runpy, sys
sys.argv.extend(["--deadline",os.environ["B2_PROCESS_DEADLINE"]])
runpy.run_module("train",run_name="__main__")
