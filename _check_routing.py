import sys
sys.stdout.reconfigure(encoding='utf-8')
content = open('apps/api/src/services/ocr/routing.py', encoding='utf-8').read()
print(f'len={len(content)} lines={content.count(chr(10))}')
print(f'has_classify={"def classify_line" in content}')
print(f'has_route={"ROUTE_WHOLE_VL" in content}')
print(f'has_route_mode={"route_mode" in content}')
