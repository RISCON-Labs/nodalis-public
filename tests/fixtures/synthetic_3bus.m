function mpc = synthetic_3bus
% Minimal original 3-bus AC-OPF smoke test fixture (Copyright (c) 2026 RISCON Co., Ltd., MIT OR Apache-2.0).
% Constructed cleanly from scratch for CI and offline verification; NOT derived from PGLib-OPF.
mpc.version = '2';
mpc.baseMVA = 100;

%% bus_i  type  Pd   Qd   Gs  Bs  area  Vm   Va  baseKV  zone  Vmax  Vmin
mpc.bus = [
    1  3  20.0   8.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
    2  2  40.0  15.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
    3  1  60.0  20.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
];

%% bus  Pg   Qg  Qmax  Qmin  Vg  mBase  status  Pmax  Pmin
mpc.gen = [
    1  70.0  20.0   80.0  -50.0  1.00  100  1  150.0  10.0;
    2  55.0  25.0   80.0  -50.0  1.00  100  1  120.0  10.0;
];

%% fbus tbus   r      x      b     rateA  rateB  rateC  ratio  angle  status  angmin  angmax
mpc.branch = [
    1  2  0.020  0.080  0.020  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
    1  3  0.025  0.100  0.025  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
    2  3  0.018  0.075  0.020  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
];

%% model  startup  shutdown  n  c2     c1    c0
mpc.gencost = [
    2  0  0  3  0.015  18.0  100.0;
    2  0  0  3  0.022  21.0  120.0;
];
