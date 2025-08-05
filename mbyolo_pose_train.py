from ultralytics import YOLO
import argparse
import os

ROOT = os.path.abspath('.') + "/"


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=ROOT + 'ultralytics/cfg/datasets/coco-pose-edit.yaml', help='dataset.yaml path')
    parser.add_argument('--config', type=str, default=ROOT + '/ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T-pose.yaml', help='model path(s)')
    parser.add_argument('--weights', type=str, default=ROOT + '/output_dir/mscoco/mambayolo16/weights/last.pt', help='initial weights path')
    parser.add_argument('--batch_size', type=int, default=10, help='batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--task', default='train', help='train, val, test, speed or study')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=10, help='max dataloader workers (per RANK in DDP mode)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--optimizer', default='SGD', help='SGD, Adam, AdamW')
    parser.add_argument('--amp', action='store_true', help='open amp')
    parser.add_argument('--project', default=ROOT + '/output_dir/mscoco', help='save to project/name')
    parser.add_argument('--name', default='mambayolo', help='save to project/name')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--resume', type=str, default='', help='resume training from last.pt (use "true" or path to checkpoint)')
    opt = parser.parse_args()
    return opt


if __name__ == '__main__':
    opt = parse_opt()
    task = opt.task
    
    # 构建基本参数
    args = {
        "data": opt.data,
        "epochs": opt.epochs,
        "workers": opt.workers,
        "batch": opt.batch_size,
        "optimizer": opt.optimizer,
        "device": opt.device,
        "amp": opt.amp,
        "project": opt.project,
        "name": opt.name,
    }
    
    # 处理模型初始化和 resume 逻辑
    if opt.resume.lower() in ['true', '1', 'yes']:
        # 查找最新的检查点
        import glob
        checkpoint_pattern = f"{opt.project}/{opt.name}*/weights/last.pt"
        checkpoints = glob.glob(checkpoint_pattern)
        
        if checkpoints:
            # 使用最新的检查点初始化模型
            latest_checkpoint = max(checkpoints, key=os.path.getctime)
            print(f"Resuming training from: {latest_checkpoint}")
            
            # 读取检查点信息
            import torch
            ckpt = torch.load(latest_checkpoint, map_location='cpu', weights_only=False)
            start_epoch = ckpt.get('epoch', 0) + 1
            
            print(f"Checkpoint was at epoch: {ckpt.get('epoch', 0)}")
            print(f"Will resume from epoch: {start_epoch}")
            print(f"Target total epochs: {opt.epochs}")
            
            if opt.epochs <= start_epoch:
                print(f"WARNING: Target epochs ({opt.epochs}) <= current epoch ({start_epoch})")
                print(f"Setting epochs to {start_epoch + 50} to continue training")
                args["epochs"] = start_epoch + 50
            
            model_conf = latest_checkpoint
            # 添加 resume 参数到 args 中
            args["resume"] = True
        else:
            print("No checkpoint found, starting from config")
            model_conf = opt.config
            
    elif opt.resume.lower() not in ['false', '0', 'no'] and os.path.exists(opt.resume):
        # 使用指定的检查点路径
        print(f"Resuming training from: {opt.resume}")
        model_conf = opt.resume
        # 添加 resume 参数到 args 中
        args["resume"] = True
    else:
        # 从配置文件开始
        print("Starting training from config")
        model_conf = opt.config
    task_type = {
        "train": YOLO(model_conf).train(**args),
        "val": YOLO(model_conf).val(**args),
        "test": YOLO(model_conf).test(**args),
    }
    task_type.get(task)
