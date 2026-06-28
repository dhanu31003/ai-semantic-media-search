import os
import sys
import urllib.request
import asyncio

# ==========================================
# 0. CRITICAL WINDOWS PORTABILITY & STABILITY FIXES
# ==========================================

# 1. Fix ProactorEventLoop Access Violation crash (0xC0000005) in windows_events.py
# Forces the use of WindowsSelectorEventLoopPolicy instead of IOCP ProactorEventLoop,
# which crashes Python C-core when sockets are closed or reset.
if sys.platform == 'win32':
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

# 2. Banish the winhttp.dll access violation crash (0xc0000005) once and for all!
# This monkeypatches urllib's proxy detection to completely bypass winhttp.dll registry checks on Windows,
# preventing crashes when Streamlit or other libraries perform network/telemetry checks from child threads.
urllib.request.getproxies = lambda: {}

import faulthandler
# Enable crash logs
faulthandler.enable()

# Set dummy environment proxies to prevent gRPC / urllib from falling back to Windows winhttp.dll registry checks.
# no_proxy="*" ensures no actual proxy is ever contacted for local/remote connections.
os.environ["http_proxy"] = "http://127.0.0.1:9999"
os.environ["https_proxy"] = "http://127.0.0.1:9999"
os.environ["no_proxy"] = "*"
os.environ["grpc_proxy"] = "http://127.0.0.1:9999"
os.environ["no_grpc_proxy"] = "*"

# 3. Fix OpenMP duplicate runtime initialization crash (Error #15) on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 4. Force PyTorch to use CPU and disable CUDA initialization to prevent driver/web crashes
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# 5. Disable Streamlit file watcher completely to prevent file access/permission crashes on Windows
os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"
os.environ["STREAMLIT_SERVER_WATCH_FILE_SYSTEM"] = "false"

# 6. Disable tqdm background monitor thread to prevent access violations on Windows shutdown/runs
os.environ["TQDM_MONITOR_INTERVAL"] = "0"

# 7. Disable Streamlit telemetry to prevent network calls
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

from streamlit.web.cli import main

if __name__ == '__main__':
    # Set sys.argv so that click group runs 'run phase4_streamlit_ui.py'
    # Preserve any additional command-line arguments the user might have passed
    sys.argv = [sys.argv[0], 'run', 'phase4_streamlit_ui.py'] + sys.argv[1:]
    
    # Start the Streamlit application
    main()
