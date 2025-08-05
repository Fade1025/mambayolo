from ultralytics import YOLO  # 若你是自定义模型类，请替换这里
import os

def run_detection():
    # ==== 配置区域（你只需要修改这里） ====
    weights_path = "yolov8n.pt"         # 模型权重文件
    source = "ultralytics/assets/bus.jpg"             # 图片/视频路径，或摄像头：0
    save_dir = "runs/detect/mamba"         # 推理结果保存路径
    conf_threshold = 0.25                  # 置信度阈值（可选）
    show = True                            # 是否实时显示窗口
    # ========================================

    # 加载模型
    model = YOLO(weights_path)  # 替换为你的 MambaYOLO 类也可以

    # 推理
    results = model(source, save=True, save_dir=save_dir, conf=conf_threshold, show=show)

    print(f"检测完成！结果保存在：{save_dir}")

if __name__ == "__main__":
    run_detection()