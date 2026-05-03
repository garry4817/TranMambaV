"""
original code from thohemp:
https://github.com/thohemp/6DRepNet/blob/master/sixdrepnet/utils.py
"""
import numpy as np
import torch,os
import scipy.io as sio
import cv2
import torch.nn.functional as F
from math import cos, sin
def plot_pose_cube(img, yaw, pitch, roll, tdx=None, tdy=None, size=150.):
    # Input is a cv2 image
    # pose_params: (pitch, yaw, roll, tdx, tdy)
    # Where (tdx, tdy) is the translation of the face.
    # For pose we have [pitch yaw roll tdx tdy tdz scale_factor]

    p = pitch * np.pi / 180
    y = -(yaw * np.pi / 180)
    r = roll * np.pi / 180
    if tdx != None and tdy != None:
        face_x = tdx - 0.50 * size 
        face_y = tdy - 0.50 * size

    else:
        height, width = img.shape[:2]
        face_x = width / 2 - 0.5 * size
        face_y = height / 2 - 0.5 * size

    x1 = size * (cos(y) * cos(r)) + face_x
    y1 = size * (cos(p) * sin(r) + cos(r) * sin(p) * sin(y)) + face_y 
    x2 = size * (-cos(y) * sin(r)) + face_x
    y2 = size * (cos(p) * cos(r) - sin(p) * sin(y) * sin(r)) + face_y
    x3 = size * (sin(y)) + face_x
    y3 = size * (-cos(y) * sin(p)) + face_y


    # Draw base in red
    cv2.line(img, (int(face_x), int(face_y)), (int(x1),int(y1)),(0,0,255),3)
    cv2.line(img, (int(face_x), int(face_y)), (int(x2),int(y2)),(0,0,255),3)
    cv2.line(img, (int(x2), int(y2)), (int(x2+x1-face_x),int(y2+y1-face_y)),(0,0,255),3)
    cv2.line(img, (int(x1), int(y1)), (int(x1+x2-face_x),int(y1+y2-face_y)),(0,0,255),3)
    # Draw pillars in blue
    cv2.line(img, (int(face_x), int(face_y)), (int(x3),int(y3)),(255,0,0),2)
    cv2.line(img, (int(x1), int(y1)), (int(x1+x3-face_x),int(y1+y3-face_y)),(255,0,0),2)
    cv2.line(img, (int(x2), int(y2)), (int(x2+x3-face_x),int(y2+y3-face_y)),(255,0,0),2)
    cv2.line(img, (int(x2+x1-face_x),int(y2+y1-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(255,0,0),2)
    # Draw top in green
    cv2.line(img, (int(x3+x1-face_x),int(y3+y1-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(0,255,0),2)
    cv2.line(img, (int(x2+x3-face_x),int(y2+y3-face_y)), (int(x3+x1+x2-2*face_x),int(y3+y2+y1-2*face_y)),(0,255,0),2)
    cv2.line(img, (int(x3), int(y3)), (int(x3+x1-face_x),int(y3+y1-face_y)),(0,255,0),2)
    cv2.line(img, (int(x3), int(y3)), (int(x3+x2-face_x),int(y3+y2-face_y)),(0,255,0),2)

    return img

def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size = 100):

    pitch = pitch * np.pi / 180
    yaw = -(yaw * np.pi / 180)
    roll = roll * np.pi / 180

    if tdx != None and tdy != None:
        tdx = tdx
        tdy = tdy
    else:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    # X-Axis pointing to right. drawn in red
    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy

    # Y-Axis | drawn in green
    #        v
    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy

    # Z-Axis (out of the screen) drawn in blue
    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    cv2.line(img, (int(tdx), int(tdy)), (int(x1),int(y1)),(0,0,255),4)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2),int(y2)),(0,255,0),4)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3),int(y3)),(255,0,0),4)

    return img


def get_pose_params_from_mat(mat_path):
    # This functions gets the pose parameters from the .mat
    # Annotations that come with the Pose_300W_LP dataset.
    mat = sio.loadmat(mat_path)
    # [pitch yaw roll tdx tdy tdz scale_factor]
    pre_pose_params = mat['Pose_Para'][0]
    # Get [pitch, yaw, roll, tdx, tdy]
    pose_params = pre_pose_params[:5]
    return pose_params

def get_ypr_from_mat(mat_path):
    # Get yaw, pitch, roll from .mat annotation.
    # They are in radians
    mat = sio.loadmat(mat_path)
    # [pitch yaw roll tdx tdy tdz scale_factor]
    pre_pose_params = mat['Pose_Para'][0]
    # Get [pitch, yaw, roll]
    pose_params = pre_pose_params[:3]
    return pose_params

def get_pt2d_from_mat(mat_path):
    # Get 2D landmarks
    mat = sio.loadmat(mat_path)
    pt2d = mat['pt2d']
    return pt2d

# batch*n
def normalize_vector( v, use_gpu=True):
    batch = v.shape[0]

    v_mag = torch.sqrt(torch.sum(v ** 2, dim=1, keepdim=True)) 

    eps = torch.tensor([1e-8], device=v.device)
    v_mag = torch.max(v_mag, eps)  # shape [batch,1]

    v_mag = v_mag.expand_as(v)  # shape [batch, dim]

    v = v / v_mag
    return v
    
# u, v batch*n
def cross_product( u, v):
    batch = u.shape[0]
    i = u[:,1]*v[:,2] - u[:,2]*v[:,1]
    j = u[:,2]*v[:,0] - u[:,0]*v[:,2]
    k = u[:,0]*v[:,1] - u[:,1]*v[:,0]
        
    out = torch.cat((i.view(batch,1), j.view(batch,1), k.view(batch,1)),1)#batch*3
        
    return out
        
    
#poses batch*6
#poses
def compute_rotation_matrix_from_ortho6d(poses, use_gpu=True):
    x_raw = poses[:,0:3]#batch*3
    y_raw = poses[:,3:6]#batch*3
        
    x = normalize_vector(x_raw, use_gpu) #batch*3
    z = cross_product(x,y_raw) #batch*3
    z = normalize_vector(z, use_gpu)#batch*3
    y = cross_product(z,x)#batch*3
        
    x = x.view(-1,3,1)
    y = y.view(-1,3,1)
    z = z.view(-1,3,1)
    matrix = torch.cat((x,y,z), 2) #batch*3*3
    return matrix


#input batch*4*4 or batch*3*3
#output torch batch*3 x, y, z in radiant
#the rotation is in the sequence of x,y,z
def compute_euler_angles_from_rotation_matrices(rotation_matrices, use_gpu=True):
    batch=rotation_matrices.shape[0]
    R=rotation_matrices
    sy = torch.sqrt(R[:,0,0]*R[:,0,0]+R[:,1,0]*R[:,1,0])
    singular= sy<1e-6
    singular=singular.float()
        
    x=torch.atan2(R[:,2,1], R[:,2,2])
    y=torch.atan2(-R[:,2,0], sy)
    z=torch.atan2(R[:,1,0],R[:,0,0])
    
    xs=torch.atan2(-R[:,1,2], R[:,1,1])
    ys=torch.atan2(-R[:,2,0], sy)
    zs=R[:,1,0]*0
        
    if use_gpu:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3).cuda())
    else:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3))  
    out_euler[:,0]=x*(1-singular)+xs*singular
    out_euler[:,1]=y*(1-singular)+ys*singular
    out_euler[:,2]=z*(1-singular)+zs*singular
        
    return out_euler

def get_R(x,y,z):
    ''' Get rotation matrix from three rotation angles (radians). right-handed.
    Args:
        angles: [3,]. x, y, z angles
    Returns:
        R: [3, 3]. rotation matrix.
    '''
    # x pitch
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(x), -np.sin(x)],
                   [0, np.sin(x), np.cos(x)]])
    # y yaw
    Ry = np.array([[np.cos(y), 0, np.sin(y)],
                   [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    # z roll
    Rz = np.array([[np.cos(z), -np.sin(z), 0],
                   [np.sin(z), np.cos(z), 0],
                   [0, 0, 1]])

    R = Rz.dot(Ry.dot(Rx))
    return R

def _find_last_decoder_attention_module(model):
    """
    從 TokenHPE 中找到 Orientation_Blocks.transformer.layers 裡最後一個 Attention 模組
    結構：Residual( PreNorm( Attention(...) ) ) 與 Residual( PreNorm( FeedForward(...) ) ) 交錯。:contentReference[oaicite:3]{index=3}
    """
    layers = model.Ori_blocks.transformer.layers  # ModuleList
    last_attn = None
    # Residual.fn -> PreNorm；Residual.fn.fn -> Attention 或其他
    for layer in layers:
        try:
            if layer.__class__.__name__ == "Residual":
                prenorm = layer.fn
                target = getattr(prenorm, "fn", None)
                if target is not None and target.__class__.__name__ == "Attention":
                    last_attn = target
        except Exception:
            pass
    if last_attn is None:
        raise RuntimeError("找不到最後一層 Attention（可能被 Mamba 取代或深度為 0）。")
    return last_attn

def tokenhpe_lastlayer_heatmaps(model, img_tensor, orient_token_indices=None,
                                patch_grid=(14,14), aggregate="max",
                                save_dir="./final/vis", return_arrays=False,
                                model_name=None, img_num=None):
    """
    取 TokenHPE 最後一層 Decoder Attention 的 Orientation→Patch 單層熱圖。
    - model: 已載入權重的 TokenHPE
    - img_tensor: [1,3,H,W]，標準化後的張量（和推論一致）
    - orient_token_indices: 指定要可視化的 orientation token index 列表（預設 0..num_ori_tokens）
    - patch_grid: (14,14)，對應 196 個 patch（排除 CLS）:contentReference[oaicite:4]{index=4}
    - aggregate: "max" 或 "mean"（彙整 9 張成一張）
    - return_arrays: 是否回傳 numpy 陣列 (每張 HxW 的 heatmap、overlay)

    會在 save_dir 下輸出：
    - attn_lastlayer_ori_{k}.png（每個 orientation token 的疊圖）
    - attn_lastlayer_ori_aggregate.png（聚合疊圖）
    """
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device

    # 前向一次，把最後一層 Attention 的權重存到 Attention.attn_weights
    with torch.no_grad():
        _ = model(img_tensor.to(device))  # forward 後 Attention 內部會保存 self.attn_weights（形狀：B,H,N,N）:contentReference[oaicite:5]{index=5}

    last_attn = _find_last_decoder_attention_module(model)  # 取得 Attention 模組
    attn = last_attn.attn_weights  # [B, heads, N, N]
    if attn is None:
        raise RuntimeError("最後一層 Attention 未提供 attn_weights。請確認前向是否經過該 Attention。")

    attn = attn[0].detach().cpu()     # [heads, N, N]
    attn = attn.mean(dim=0)           # 合併多頭：取平均 [N, N]

    num_ori = model.Ori_blocks.num_ori_tokens             # 預設 9
    total_plus_ori = attn.shape[0]                        # N = 9 + 196（196 patch）:contentReference[oaicite:6]{index=6}
    num_tokens_from_vit = total_plus_ori - num_ori        # 197
    # token 佈局是：[ 0..8 (ori) | 9..(9+196) (CLS+patch) ] → 我們要排除 CLS，只取 196 個 patch
    vit_block_start = num_ori
    num_patches = num_tokens_from_vit       # 196
    ph, pw = patch_grid
    assert ph * pw == num_patches, f"patch_grid={patch_grid} 與實際 patch 數 {num_patches} 不一致。"

    if orient_token_indices is None:
        orient_token_indices = list(range(num_ori))

    # 取得原圖（用於疊圖）
    # img_tensor: [1,3,H,W]，反標準化只為顯示；若你已有原圖，用那張也可
    img_show = img_tensor[0].detach().cpu()
    # 嘗試反標準化（按照 inference.py 的 Normalize）:contentReference[oaicite:7]{index=7}
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    img_vis = (img_show * std + mean).clamp(0,1)
    img_h, img_w = img_vis.shape[1], img_vis.shape[2]
    orig_rgb = (img_vis.permute(1,2,0).numpy() * 255).astype(np.uint8)
    orig_bgr = orig_rgb[..., ::-1]

    per_ori_heatmaps = []
    for k in orient_token_indices:
        # 取「第 k 個 orientation token」對「所有 patch（排除 CLS）」的注意力
        vec = attn[k, vit_block_start: vit_block_start+num_patches]  # [196]
        heat = vec.view(ph, pw).unsqueeze(0).unsqueeze(0)  # [1,1,14,14]
        heat = F.interpolate(heat, size=(img_h, img_w), mode="bilinear", align_corners=False).squeeze().numpy()

        # normalize 到 [0,1]
        hmin, hmax = float(heat.min()), float(heat.max())
        heat = np.zeros_like(heat, dtype=np.float32) if hmax - hmin < 1e-12 else (heat - hmin) / (hmax - hmin)
        heat = np.power(heat, 3)

        # 疊圖
        heat_color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(orig_bgr, 0.6, heat_color, 0.4, 0)
        out_path = os.path.join(save_dir, f"{model_name}_{img_num}_ori_{k+1}.png")
        #cv2.imwrite(out_path, overlay)
        per_ori_heatmaps.append(heat)

    # 聚合
    stack = np.stack(per_ori_heatmaps, axis=0)  # [num_ori, H, W]
    if aggregate == "mean":
        agg = stack.mean(axis=0)
    else:
        agg = stack.max(axis=0)
    agg_color = cv2.applyColorMap((agg * 255).astype(np.uint8), cv2.COLORMAP_JET)
    agg_overlay = cv2.addWeighted(orig_bgr, 0.6, agg_color, 0.4, 0)
    cv2.imwrite(os.path.join(save_dir, f"{model_name}_{img_num}_ori_aggregate.png"), agg_overlay)

    if return_arrays:
        # 轉回 RGB 給上層如需顯示
        rgb_overlays = []
        for k in orient_token_indices:
            p = os.path.join(save_dir, f"{model_name}_lastlayer_ori_{k+1}.png")
            rgb_overlays.append(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        agg_rgb = cv2.cvtColor(agg_overlay, cv2.COLOR_BGR2RGB)
        return per_ori_heatmaps, rgb_overlays, agg, agg_rgb