function mpc = synthetic_3bus_infeasible
% Physically infeasible 3-bus AC-OPF negative control (Copyright (c) 2026 RISCON Co., Ltd., MIT OR Apache-2.0).
% Total active load (450 MW) strictly exceeds total online generator Pmax (270 MW).
mpc.version = '2';
mpc.baseMVA = 100;

mpc.bus = [
    1  3  100.0  20.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
    2  2  150.0  30.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
    3  1  200.0  40.0  0  0  1  1.00  0.0  230  1  1.06  0.94;
];

mpc.gen = [
    1  70.0  20.0   80.0  -50.0  1.00  100  1  150.0  10.0;
    2  55.0  25.0   80.0  -50.0  1.00  100  1  120.0  10.0;
];

mpc.branch = [
    1  2  0.020  0.080  0.020  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
    1  3  0.025  0.100  0.025  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
    2  3  0.018  0.075  0.020  120.0  120.0  120.0  0.0  0.0  1  -30.0  30.0;
];

mpc.gencost = [
    2  0  0  3  0.015  18.0  100.0;
    2  0  0  3  0.022  21.0  120.0;
];
