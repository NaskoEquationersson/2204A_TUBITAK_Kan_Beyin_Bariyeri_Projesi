from matplotlib import pyplot as plt

fig, axd = plt.subplot_mosaic([['upleft', 'upright'],
                               ['low', 'low']], layout='constrained')
axd['upleft'].set_title('upleft')
#axd['lowleft'].set_title('lowleft')
axd['upright'].set_title('upright')
#axd['lowright'].set_title('lowright')
axd['low'].set_title('low')
plt.show()