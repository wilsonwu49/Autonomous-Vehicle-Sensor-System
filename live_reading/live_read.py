import mmwave as mm
from mmwave.dataloader import DCA1000

#how to begin recording?
dca = DCA1000()
adc_data = dca.read(timeout=5)
frame = dca.organize(adc_data, 128, 4, 256)

print(frame)