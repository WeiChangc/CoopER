import numpy as np

def select_rois(reference,size=128,count=4,threshold=-500,min_fraction=.25):
    """在参考图固定网格选有足够体内像素的区域，再均匀取样，不看模型输出。"""
    candidates=[]
    for y in range(0,reference.shape[0]-size+1,size):
        for x in range(0,reference.shape[1]-size+1,size):
            fraction=float(np.mean(reference[y:y+size,x:x+size]>threshold))
            if fraction>=min_fraction:candidates.append({'y':y,'x':x,'size':size,'body_fraction':fraction})
    if len(candidates)>count:
        candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,count).round().astype(int)]
    return candidates
