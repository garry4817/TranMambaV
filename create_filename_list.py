## Amir Shahroudy  
# https://github.com/shahroudy

import os, sys, argparse
import numpy as np
import utils
from tqdm import tqdm
def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(
        description='Create filenames list txt file from datasets root dir.'
        ' For head pose analysis.')
    parser.add_argument(
        '--dataset', 
        dest='dataset', 
        help='Dataset type. (BIWI/Pose_300W_LP)',
        default='Pose_300W_LP', 
        type=str)
    parser.add_argument('--root_dir = ', 
        dest='root_dir', 
        help='root directory of the datasets files', 
        default='F:/300W_LP',
        type=str)
    parser.add_argument('--filename', 
        dest='filename', 
        help='Output filename.',
        default='files.txt', 
        type=str)
    args = parser.parse_args()

    return args

if __name__ == '__main__':
    args = parse_args()

    os.chdir(args.root_dir) # change directory to current dir './datasets/300W_LP'

    file_counter = 0
    rej_counter = 0
    outfile = open(args.filename, 'w')

    for root, dirs, files in os.walk('.'): # os.walk(): traverse all sub-dirs
        for f in tqdm(files):
            if (args.dataset == 'BIWI') & (f[-4:] == '.jpg'): 
                mat_path = os.path.join(root, f.replace('.jpg', '.mat')) # f=f.replace(old,new)
                # We get the pose in radians
                pose = utils.get_ypr_from_mat(mat_path)
                # And convert to degrees.
                pitch = pose[0] * 180 / np.pi
                yaw = pose[1] * 180 / np.pi
                roll = pose[2] * 180 / np.pi

                if abs(pitch) <= 99 and abs(yaw) <= 99 and abs(roll) <= 99:
                    if file_counter > 0:
                        outfile.write('\n')
                    outfile.write(root + "/" + f[:-4])
                    file_counter += 1
                else:
                   rej_counter += 1
            else:
                if  f[-4:] == '.jpg' and f != None: 
                    outfile.write('\n')
                    outfile.write('.'+root[1:] + "/" + f[:-4])
                    file_counter += 1

    outfile.close()
    print(f'{file_counter} files listed! {rej_counter} files had out-of-range'
        f' values and kept out of the list!')