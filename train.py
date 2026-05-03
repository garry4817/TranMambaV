import os,sys,math
import argparse
import torch
import torch.nn.utils.prune as prune
import torch_pruning as tp
import torchvision
from torchvision import transforms
import torch.backends.cudnn as cudnn
import datasets
import platform
from loss import TokenGuideLoss, DistillationLoss
from model import TokenHPE, Hopenet, TriNet


def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(
        description='Train TokenHPE model.')
    parser.add_argument(
        '--gpu', dest='gpu_id', help='GPU device id to use [0]',
        default=0, type=int)
    parser.add_argument(
        '--num_epochs', dest='num_epochs',
        help='Maximum number of training epochs.',
        default=60, type=int)
    parser.add_argument(
        '--batch_size', dest='batch_size', help='Batch size.',
        default=64, type=int)
    parser.add_argument(
        '--lr', dest='lr', help='Base learning rate.',
        default=0.00001, type=float)
    parser.add_argument(
        '--dataset', dest='dataset', help='Dataset type. (BIWI/Pose_300W_LP)',
        default='Pose_300W_LP', type=str)
    parser.add_argument(
        '--data_dir', dest='data_dir', help='Directory path for data.',
        default='./datasets/300W_LP', type=str)
    # examples
    # 300W_LP dataset: './datasets/300W_LP'
    # BIWI dataset: "./datasets/BIWI/BIWI_70_30_train.npz"
    parser.add_argument(
        '--filename_list', dest='filename_list',
        help='Path to text file containing relative paths for every example.',
        default='./datasets/300W_LP/files.txt', type=str)
    # examples
    # 300W_LP dataset: "./datasets/300W_LP/files.txt"
    parser.add_argument(
        '--alpha', dest='alpha', help='alpha in TokenGuideLoss.',
        default=0.6, type=float)
    parser.add_argument(
        '--beta', dest='beta', help='beta in DistillationLoss.',
        default=0.6, type=float)
    # intermediate weights
    parser.add_argument(
        '--snapshot', dest='snapshot', help='Path of model snapshot.(xxx.tar format)',
        default='weights/TokenHPEv1-ViTB-224_224-patch16.tar', type=str)
    # pretrained feature extractor weights (ViT)
    parser.add_argument(
        '--weights', dest='weights', help='Whether to use pretrained VIT-B/16 weights',
        default='', type=str)
    # examples
    # ./weights/vit_base_patch16_224_in21k.pth
    parser.add_argument(
        '--describe', dest='describe', help='Describe saving directory name.',
        default='', type=str)
    parser.add_argument(
        '--output_string', dest='output_string',
        help='String appended to output snapshots.', default='date_MM_DD', type=str)
    parser.add_argument('--encoder_depth',
                        dest='encoder_depth', help='Model depth.',
                        default=12, type=int)
    parser.add_argument('--decoder_depth',
                        dest='decoder_depth', help='Model depth.',
                        default=3, type=int)
    parser.add_argument('--distill_rate',
                        dest='lamda', help='lambda, 0.225 is best in windows',
                        default=0.225, type=float)
    parser.add_argument('--ffnprune_rate',
                        dest='ffnprune_rate', help='ffnprune_rate, 0.3 best in windows',
                        default=0.45, type=float)
    args = parser.parse_args()
    return args


if __name__ == '__main__':

    args = parse_args()
    cudnn.enabled = True
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    encoder_depth = args.encoder_depth
    decoder_depth = args.decoder_depth
    lamda = args.lamda
    ffnprune_rate = args.ffnprune_rate
    distill = True if lamda > 0 and lamda < 1 else False 
    ffnprune = True if ffnprune_rate > 0 and ffnprune_rate < 1 else False
    if platform.system() == 'Windows':
        ffnprune = False
    gpu = args.gpu_id
    teacher_path = 'weights/trinet.tar'
    Teachertrain = False
    if Teachertrain == True:
        args.snapshot = 'weights/resnet50.pth'
        distill = False
        ffnprune = False
        args.lr=0.00001
    
    if not os.path.exists('output/snapshots'):
        os.makedirs('output/snapshots')

    summary_name = '{}_{}_batch_size{}'.format(
        'TokenHPE', args.describe, args.batch_size)

    if not os.path.exists('output/snapshots/{}'.format(summary_name)):
        os.makedirs('output/snapshots/{}'.format(summary_name))
    validation_path = 'output/snapshots/{}'.format(summary_name) + 'validation.txt'
    if distill:
        teachmodel = TriNet()#Hopenet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3])#
        if teacher_path != "":
                assert os.path.exists(teacher_path), "weights file: '{}' not exist.".format(teacher_path)
                weights_dict = torch.load(teacher_path, map_location="cuda")
                print("use pretrained Hopenet weights!")
                print(teachmodel.load_state_dict(weights_dict['model_state_dict'], strict=False))
                teachmodel.eval()
        teachmodel.to('cuda')

    if Teachertrain == False:
        model = TokenHPE(
                    num_ori_tokens=9,
                    encoder_depth=encoder_depth,
                    decoder_depth=decoder_depth,
                    heads=8,
                    embedding='sine',
                    ViT_weights=args.weights,
                    dim=128
                    )
    else:
        model = Hopenet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3])#TriNet()#
    
    if not args.snapshot == '':
        print(args.snapshot)
        saved_state_dict = torch.load(args.snapshot)
        if Teachertrain is False:
            model.load_state_dict(saved_state_dict['model_state_dict'], strict=False)
        else:
            model.load_state_dict(saved_state_dict, strict=False)
        print("Intermediate weights used!")

    if ffnprune:
        device = next(model.parameters()).device
        model.eval()

        example_inputs = (torch.randn(1, 3, 224, 224).to(device),)

        DG = tp.DependencyGraph().build_dependency(
            model.feature_extractor,
            example_inputs=example_inputs
        )

        ALIGN = 16

        for i, block in enumerate(model.feature_extractor.blocks):
            fc1 = block.mlp.fc1
            fc2 = block.mlp.fc2

            out_dim = fc1.out_features
            target_dim = int(out_dim * (1 - ffnprune_rate))
            target_dim = (target_dim // ALIGN) * ALIGN
            num_prune = out_dim - target_dim

            if num_prune <= 0:
                continue

            importance = (
                torch.norm(fc1.weight.detach(), p=2, dim=1) *
                torch.norm(fc2.weight.detach(), p=2, dim=0)
            )

            prune_idxs = torch.topk(
                importance,
                k=num_prune,
                largest=False
            ).indices.sort().values

            pruning_group = DG.get_pruning_group(
                fc1,
                tp.prune_linear_out_channels,
                idxs=prune_idxs.tolist()
            )

            if DG.check_pruning_group(pruning_group):
                pruning_group.prune()
        model.train()
            
    model.to("cuda")
    print('Loading data and preprocessing...')
    flat_epochs = num_epochs // 4 * 4

    for epoch in range(num_epochs):

        # ---------- Stage 1 ----------
        if epoch < flat_epochs // 4:            
            for block in model.feature_extractor.blocks[:-2]:# Freeze encoder 前 N-2 層
                for param in block.parameters():
                    param.requires_grad = False
                for module in block.modules():
                    if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                        module.eval()

        # ---------- Stage 2 ----------
        elif epoch < flat_epochs * 3 // 4:
            if epoch == flat_epochs // 4:
                lamda *= 0.5  

            for block in model.feature_extractor.blocks[:-2]:
                for param in block.parameters():
                    param.requires_grad = True
                for module in block.modules():
                    if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                        module.train()

        # ---------- Stage 3 ----------
        else:
            if epoch == flat_epochs * 3 // 4:
                lamda = 0.0   

            for param in model.parameters():
                param.requires_grad = True
            for module in model.modules():
                if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    module.train()

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])

    transformations = transforms.Compose([transforms.Resize(240),
                                          transforms.RandomCrop(224),
                                          transforms.ToTensor(),
                                          normalize])

    pose_dataset = datasets.getDataset(
        args.dataset, args.data_dir, args.filename_list, transformations)

    train_loader = torch.utils.data.DataLoader(
        dataset=pose_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=1)

    crit = TokenGuideLoss(alpha=args.alpha).cuda(gpu)
    loss_fn = DistillationLoss().cuda(gpu)

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(pg, lr=args.lr)
    # if not args.snapshot == '':
    #     optimizer.load_state_dict(saved_state_dict['optimizer_state_dict'])


    # learning rate decay
    milestones = [20, 40]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.5)

    print('Starting training.')
    for epoch in range(num_epochs):
        loss_sum = .0
        iter = 0
        for i, (images, gt_mat, cont_labels, _) in enumerate(train_loader):        
            iter += 1
            images = torch.Tensor(images).cuda(gpu)
            if distill:    
                with torch.no_grad():
                    _, _, t_feat = teachmodel(images)# Forward pass
            pred, ori_9_d, s_feat = model(images) # pred:final prediction; dir_6_d: prediction on all orientations

            overall_loss, pred_loss, ori_loss = crit(gt_mat.cuda(gpu), pred, cont_labels, ori_9_d)
            if distill:
                loss_distill = loss_fn(s_feat, t_feat)
                overall_loss += loss_distill * lamda
            optimizer.zero_grad()
            overall_loss.backward(retain_graph=True)
            optimizer.step()

            loss_sum += overall_loss.item()

            if (i+1) % 5 == 0:
                print('Epoch [%d/%d],\t Iteration [%d/%d] \t Overall Loss: %.2f,\t Prediction Loss: %.5f,\t Orientation Loss: %.5f.'
                    % (
                        epoch+1,
                        num_epochs,
                        i+1,
                        len(pose_dataset)//batch_size,
                        overall_loss.item(),
                        pred_loss.item(),
                        ori_loss.item(),
                    )
                    ,end = '')
                if distill:
                    print('\tDistill Loss: %.2f'%(loss_distill))
                else:
                    print('')
                with open(validation_path,'a') as f:
                    if distill:
                        f.write('Epoch [%d/%d],\t Iteration [%d/%d] \t Overall Loss: %.2f,\t Prediction Loss: %.5f,\t Orientation Loss: %.5f,\t Distill Loss: %.2f.\n'
                        % (
                            epoch+1,
                            num_epochs,
                            i+1,
                            len(pose_dataset)//batch_size,
                            overall_loss.item(),
                            pred_loss.item(),
                            ori_loss.item(),
                            loss_distill.item(),
                        )
                        )
                    else:
                        f.write('Epoch [%d/%d],\t Iteration [%d/%d] \t Overall Loss: %.2f,\t Prediction Loss: %.5f,\t Orientation Loss: %.5f.\n'
                        % (
                            epoch+1,
                            num_epochs,
                            i+1,
                            len(pose_dataset)//batch_size,
                            overall_loss.item(),
                            pred_loss.item(),
                            ori_loss.item(),
                        )
                        )

        scheduler.step()

        # Save models at numbered epochs.
        if epoch % 1 == 0 and epoch < num_epochs:
            print('Taking snapshot...',
                  torch.save({
                      'epoch': epoch,
                      'model_state_dict': model.state_dict(),
                      'optimizer_state_dict': optimizer.state_dict(),
                  }, 'output/snapshots/' + summary_name + '/' + args.output_string +
                      '_epoch_' + str(epoch+1) + '.tar')
                  )
