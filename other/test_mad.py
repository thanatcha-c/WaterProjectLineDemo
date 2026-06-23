import numpy as np
values = [16.930, 11.562, 16.765, 16.765]
arr = np.array(values)
median = float(np.median(arr))
mad = float(np.median(np.abs(arr - median)))
print('values:', values)
print('median:', median)
print('mad:', mad)
if mad < 1e-9:
    print('MAD too small — no filter, return all')
else:
    mask = np.abs(arr - median) / mad <= 2.5
    print('clean:', arr[mask].tolist())
    print('count:', int(mask.sum()))