import sys
import os
os.environ["WANDB_MODE"] = "offline"

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)
from utils import get_args, get_config, init, print_config
from manager import Manager
import wandb


def main(config):
    print_config(config)
    manager = Manager(config) # Operation Class


    # wandb.login(key="e5c5c0fe9b86b5328189ccb248991c153178b184")

    manager.incre_train() # incremental training
    print('[infor] end of program execution')



if __name__ == '__main__':
    cfg = get_args() # configuration parameters from the command line
    config = get_config(cfg['config']) # configuration parameters from the config file
    init(cfg, config)
    main(config)