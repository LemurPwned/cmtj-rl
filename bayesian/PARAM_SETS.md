# Parameter sets for the experiment
We keep it constant for the PIMM simulation
```
alpha = 5e-3
N = 10
```

1. In place anisotropy device 

```
Hscan = np.linspace(0e3, 500e3, N)
Ms1 = 1.65
Ms2 = 1.65
J = 1.78e-3
Ku1 = 1.05e3
Ku2 = 1.05e3
K1theta = 90
K2theta = 90
K1phi = 0
K2phi = 0

th1 = 3.99e-9
th2 = 4e-9
rp = ResistanceParameters(
    Rxx0=100, Rxy0=1, Rsmr=-0.46, Rahe=-2.7, Ramr=-0.24, l=30, w=20
)
Hoe = 5e4
sim time 12e-9
int time 1e-13
```

Field is in either x or y direction.
USE GLOBAL SPECTRUM for max line

2. Out of plane anisotropy device 

```
Hscan = np.linspace(10, 250e3, N)
Ms1 = 1.1
Ms2 = 1.0
J = 4e-5
Ku1 = 305e3
Ku2 = 728e3
K1theta = 0
K2theta = 0
K1phi = 0
K2phi = 0

th1 = 1e-9
th2 = 2.5e-9
rp = ResistanceParameters(
    Rxx0=100, Rxy0=1, Rsmr=-0.46, Rahe=-2.7, Ramr=-0.24, l=30, w=20
)
Hoe = 5e4
sim time 12e-9
int time 1e-13

Htheta = 90 
Hphi = 45
```

Field in the plane, at 45 degrees.
USE FREE LAYER SPECTRUM for max line 