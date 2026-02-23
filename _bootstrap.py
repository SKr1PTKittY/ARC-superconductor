import os
BASE = r'C:\Users\justi\Documents\GitHub\utc-superconductor'
os.makedirs(os.path.join(BASE, 'data'), exist_ok=True)
os.makedirs(os.path.join(BASE, 'results'), exist_ok=True)
print(f'Project dir: {BASE}')
print('Directories created')
