import os
from matched_humanego_replay import front_module, read

if __name__ == "__main__":
    front_module(read(os.environ["MATCHED_LEMON_CONFIG"])).main()
