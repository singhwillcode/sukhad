import traceback
import sys

try:
    with open('error_log.txt', 'w') as f:
        sys.stderr = f
        import mediapipe as mp
        print("Success importing mediapipe", file=f)
        print("Solutions:", mp.solutions, file=f)
except Exception:
    with open('error_log.txt', 'a') as f:
        traceback.print_exc(file=f)
