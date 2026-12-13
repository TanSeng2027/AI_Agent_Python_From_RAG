import os
import sys

# Cho phép `import agent`, `import rag_core` khi chạy pytest từ thư mục gốc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
