"""
"""


from eval import run
import tkinter as tk
from ui import CameraApp
import multiprocessing
import time
from screeninfo import get_monitors

PROJECT_PATH="/home/accelia/i.fujimoto/yolact_edge"
weight_path=f"{PROJECT_PATH}/weights/yolact_edge_resnet101_244_1711_v8.pth"
args = [
    "--score_threshold=0.7",
    f"--trained_model={weight_path}",
    "--top_k=100",
    "--config=turnip_restnet101_config",
    "--display",
    "--cuda=true",
    "--video_multiframe=1",
    "--use_fp16_tensorrt",
    "--only_turnip=true",
    "--video=0",
    "--disable_tensorrt",
    "--display_ajuster=false"
]

def main():
    monitors = get_monitors()
    for i, m in enumerate(monitors):
        print(f"{i}: {m}")

    target = monitors[0]

    root = tk.Tk()
    root.geometry(f"{target.width}x{target.height}+{target.x}+{target.y}")
    # root.attributes("-fullscreen", True)

    app = CameraApp(root)

    event = multiprocessing.Event()
    # multiprocessing.set_start_method("spawn", force=True)
    process = multiprocessing.Process(target=run, args=(args, app.set_frame, event, app.sizeArray, app.colorArray, app.pointArray,))
    process.daemon = True  # デーモンプロセス化
    process.start()

    def close():
        try:
            process.terminate()
        except Exception:
            pass
        try:
            app.stop()
        except Exception:
            pass

    ## windowのclose buttonのcallback
    root.protocol("WM_DELETE_WINDOW", close)
    
    def has_exception():
        # イベントが設定されている場合、またはプロセスが終了している場合はクローズ
        if event.is_set() or not process.is_alive():
            close()
        else:
            # 200msごとにチェック（UI応答性向上）
            root.after(200, has_exception)
    
    root.after(1000, has_exception)

    root.mainloop()
    
    # メインループ終了時もプロセスをクリーンアップ
    try:
        process.terminate()
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
    except Exception:
        pass
    
    
if __name__ == '__main__':
    main()
