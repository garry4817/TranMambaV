import argparse
import cv2
import os
import torch
from torchvision import transforms
import torch.backends.cudnn as cudnn
import utils
import matplotlib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from model import TokenHPE
from scipy.spatial.transform import Rotation as R
sns.set()

matplotlib.use('TkAgg')


def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(
        description='Predict using TokenHPE model')

    parser.add_argument('--model_path',
                        dest='model_path', help='model weights path',
                        default='./weights/winbest.tar', type=str)
    parser.add_argument('--show_viz',
                        dest='show_viz', help='Save images with pose cube.',
                        default=True, type=bool)
    parser.add_argument('--image_path',
                        dest='image_path', help='image_path',
                        default="", type=str)
    parser.add_argument('--save_path', dest='save_path',
                        default='./output/vis/res.png',
                        help='prediction image save path', type=str)
    parser.add_argument('--visualize_gradcam', action='store_true',
                        help='Generate Grad-CAM visualization')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    model_path = args.model_path
    GT = False
    GTdata = 'aflw2000'
    img_path = args.image_path
    img_num=img_path.split('/')[2].split('.')[0]
    img = Image.open(img_path)
    mat_path = os.path.join('./test/')+img_num+'.mat'
    rot_matrix =   torch.tensor([[[0.646012, 0.196612, -0.737572],
                                [0.273688, 0.842354, 0.464257],
                                [0.712575, -0.50178, 0.49036]]]).float()
    rot_np = rot_matrix[0].numpy()
    rot = R.from_matrix(rot_np)
    if GT == False:
        model = TokenHPE(num_ori_tokens=9,
                    encoder_depth=12,
                    decoder_depth=3, heads=8, embedding='sine', dim=128, ffn_rest=1-0.5, #heatmap_view=True,
                    image=img
                    ).to("cuda")


        print('Loading data...')


        print("Loading model...")
        if model_path != "":
            saved_state_dict = torch.load(model_path, map_location='cpu')
            if 'model_state_dict' in saved_state_dict:
                model.load_state_dict(saved_state_dict['model_state_dict'])
                print("model weight loaded!")
            else:
                model.load_state_dict(saved_state_dict)
        else:
            print("model weight failed!")

        model.to("cuda")

        model.eval()

        total = 0
        yaw_error = pitch_error = roll_error = .0
        v1_err = v2_err = v3_err = .0
    transformations = transforms.Compose([transforms.Resize(270),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    with torch.no_grad():
        img = img.convert("RGB")
        img = transformations(img)
        img = torch.unsqueeze(img, dim=0)
        img = torch.Tensor(img).to("cuda")

        if GT == False:
            R_pred, ori_9_d,_ = model(img)
                
            euler = utils.compute_euler_angles_from_rotation_matrices(
                R_pred) * 180 / np.pi
            p_pred_deg = euler[:, 0].cpu()
            y_pred_deg = euler[:, 1].cpu()
            r_pred_deg = euler[:, 2].cpu()
        elif GT == True and GTdata != 'BIWI':
            p_pred_deg = [utils.get_ypr_from_mat(mat_path)[0]* 180 / np.pi,0]
            y_pred_deg = [utils.get_ypr_from_mat(mat_path)[1]* 180 / np.pi,0]
            r_pred_deg = [utils.get_ypr_from_mat(mat_path)[2]* 180 / np.pi,0]
        else:
            euler_deg = rot.as_euler('yxz', degrees=True)
            print(euler_deg)
            y_pred_deg, p_pred_deg, r_pred_deg = [euler_deg[0],0],[euler_deg[1]*(-1),0],[euler_deg[2],0]
        print(f"Prediction: pitch:{p_pred_deg[0]:.2f}, yaw:{y_pred_deg[0]:.2f}, roll:{r_pred_deg[0]:.2f}.")

        if args.show_viz:# to show the predicted image
            cv2_img = cv2.imread(img_path)
            utils.draw_axis(cv2_img, y_pred_deg[0], p_pred_deg[0], r_pred_deg[0],  size=100) 
            # utils.plot_pose_cube(cv2_img, y_pred_deg[0], p_pred_deg[0], r_pred_deg[0], size=100)
            # cv2.imshow("Prediction", cv2_img)
            # cv2.waitKey(0)

        # save image
        # save_path = args.save_path
        # cv2.imwrite(save_path, cv2_img)
        # print("Image saved to: ", save_path)
    if args.visualize_gradcam:
        _ = utils.tokenhpe_lastlayer_heatmaps(
            model,
            img,                          
            orient_token_indices=None,    
            patch_grid=(14,14),           
            aggregate="max",
            save_dir="./final/vis",
            return_arrays=False,
            model_name=args.model_path.rsplit('/',1)[1].rsplit('.',1)[0],
            img_num=img_num
        )
        print("done")




