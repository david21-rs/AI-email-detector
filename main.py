import os
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import multiprocessing
from app import App

if __name__ == "__main__":
    # needed on Windows when using multiprocessing with the spawn method
    multiprocessing.freeze_support()
    App().mainloop()