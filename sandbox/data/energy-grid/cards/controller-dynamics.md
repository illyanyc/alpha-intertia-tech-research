# Generator controls and machine dynamics: governors, exciters, PSS (gridbench data card)

## What it is and where it comes from

Per-generator dynamic data for the gridbench benchmark cases: synchronous-machine parameters, excitation systems (AVR), turbine governors, and power system stabilizers (PSS), as published in two open dynamic datasets. OpenIPSL (BSD-3-Clause, commit 982f5ea6b069e087b5d898359b959edf9c144e9e) supplies the Kundur two-area GENROU machines and SEXS exciters (Kundur 1994, Example 12.6) and the IEEE 9-bus and IEEE 14-bus machines and AVRTypeII exciters. ANDES (GPL-3.0-or-later, commit 9341e6270cec68ebf118e67e612d28c85bc000b8) supplies the Kundur TGOV1 governors, EXDC2 exciters and IEEEST stabilizer, the IEEE 14-bus TGOV1 governors and ESST3A/EXST1 exciters, and the IEEE 39-bus GENROU, TGOV1N, IEEEX1 and IEEEST data. Where both supply a block, the OpenIPSL value is used. Parameters are per unit on the machine base (Sn, MVA) unless the model defines otherwise; time constants are in seconds. In the notebook sandbox: gridbench.dynamics(case).

No open source found here supplies governors or stabilizers for the IEEE 9-bus case; its units carry machine and exciter data only.

## Kundur two-area

Generator at bus 1. machine GENROU: Tpd0=8, Tppd0=0.03, Tppq0=0.05, H=6.5, Xd=1.8, Xq=1.7, Xpd=0.3, Xppd=0.25, Xppq=0.25, Xl=0.2, R_a=0.0025, D=0.02, S12=0.802, S10=0.186, M_b=9e+08, Xpq=0.55, Tpq0=0.4. exciter SEXS: T_AT_B=1, T_B=1, K=200, T_E=0.01, E_MIN=0, E_MAX=4. governor TGOV1: R=0.05, wref0=1, VMAX=33, VMIN=0.4, T1=0.49, T2=2.1, T3=7, Dt=0. pss IEEEST: A1=1, A2=1, A3=1, A4=1, A5=1, A6=1, T1=1, T2=1, T3=1, T4=1, T5=1, T6=1, KS=1, LSMAX=0.2, LSMIN=-0.2, VCU=1.2, VCL=0.8.

Generator at bus 2. machine GENROU: Tpd0=8, Tppd0=0.03, Tppq0=0.05, H=6.5, Xd=1.8, Xq=1.7, Xpd=0.3, Xppd=0.25, Xppq=0.25, Xl=0.2, R_a=0.0025, D=0.02, S12=0.802, S10=0.186, M_b=9e+08, Xpq=0.55, Tpq0=0.4. exciter EXDC2: TR=0.02, TA=0.02, TC=1, TB=1, TE=0.83, TF1=1.246, KF1=0.0754, KA=20, KE=1, VRMAX=5.2, VRMIN=-4.16, E1=0, SE1=0, E2=1, SE2=1. governor TGOV1: R=0.05, wref0=1, VMAX=33, VMIN=0.4, T1=0.49, T2=2.1, T3=7, Dt=0.

Generator at bus 3. machine GENROU: Tpd0=8, Tppd0=0.03, Tppq0=0.05, D=0, Xd=1.8, Xq=1.7, Xpd=0.3, Xppd=0.25, Xppq=0.25, Xl=0.2, H=6.175, R_a=0.0025, S12=0.802, S10=0.186, M_b=9e+08, Xpq=0.55, Tpq0=0.4. exciter SEXS: T_AT_B=0.1, T_B=10, K=200, T_E=0.1, E_MIN=0, E_MAX=4. governor TGOV1: R=0.05, wref0=1, VMAX=33, VMIN=0.4, T1=0.49, T2=2.1, T3=7, Dt=0.

Generator at bus 4. machine GENROU: Tpd0=8, Tppd0=0.03, Tppq0=0.05, H=6.175, Xd=1.8, Xq=1.7, Xpd=0.3, Xppd=0.25, Xppq=0.25, Xl=0.2, R_a=0.0025, D=0.02, S12=0.802, S10=0.186, Xpq=0.55, Tpq0=0.4, M_b=9e+08. exciter EXDC2: TR=0.02, TA=0.02, TC=1, TB=1, TE=0.83, TF1=1.246, KF1=0.0754, KA=20, KE=1, VRMAX=5.2, VRMIN=-4.16, E1=0, SE1=0, E2=1, SE2=1. governor TGOV1: R=0.05, wref0=1, VMAX=33, VMIN=0.4, T1=0.49, T2=2.1, T3=7, Dt=0.

## IEEE 9-bus

Generator at bus 1. machine Order4: Sn=1e+08, Vn=18000, ra=0, xd=0.8958, xq=0.8645, x1d=0.1198, x1q=0.1969, T1d0=6, T1q0=0.535, M=12.8, D=0. exciter AVRTypeII: vrmin=-5, vrmax=5, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=1, Te=0.314, Tr=0.001, Ae=0.0039, Be=1.555.

Generator at bus 2. machine Order4: Sn=1e+08, Vn=13800, ra=0, xd=1.3125, x1d=0.1813, x1q=0.25, T1d0=5.89, T1q0=0.6, M=6.02, D=0, xq=1.2578. exciter AVRTypeII: vrmin=-5, vrmax=5, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=1, Te=0.314, Tr=0.001, Ae=0.0039, Be=1.555.

Generator at bus 3. machine Order4: Sn=1e+08, ra=0, xd=0.146, xq=0.0969, x1d=0.0608, x1q=0.0969, T1d0=8.96, T1q0=0.31, M=47.28, D=0, Vn=16500. exciter AVRTypeII: vrmin=-5, vrmax=5, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=1, Te=0.314, Tr=0.001, Ae=0.0039, Be=1.555.

## IEEE 14-bus

Generator at bus 1. machine Order5_Type2: Sn=6.15e+08, Vn=69000, fn=60, ra=0, xd=0.8979, xq=0.646, x1d=0.2998, x2d=0.23, x2q=0.4, T1d0=7.4, T2d0=0.03, T2q0=0.033, M=10.296, D=2. exciter AVRTypeII: Ta=0.02, Kf=0.002, Tf=1, Ke=1, Te=0.2, Tr=0.001, vrmax=7.32, vrmin=0, Ka=200. governor TGOV1: wref0=1, R=0.05, VMAX=1.05, VMIN=0.3, T1=0.05, T2=1, T3=2.1, Dt=0.

Generator at bus 2. machine Order6: Sn=6e+07, Vn=69000, fn=60, ra=0.0031, xq=0.98, x1d=0.185, x1q=0.36, x2d=0.13, x2q=0.13, T1d0=6.1, T1q0=0.3, T2q0=0.099, M=13.08, D=2, xd=1.05. exciter AVRTypeII: Ta=0.02, Tf=1, Ke=1, Tr=0.001, Ka=20, Kf=0.001, Te=1.98, vrmin=0, vrmax=4.38. governor TGOV1: wref0=1, R=0.05, VMAX=1.2, VMIN=0, T1=0.1, T2=1, T3=2.1, Dt=0.

Generator at bus 3. machine Order6: Sn=6e+07, Vn=69000, fn=60, ra=0.0031, xq=0.98, x1d=0.185, x1q=0.36, x2d=0.13, x2q=0.13, T1d0=6.1, T1q0=0.3, T2q0=0.099, M=13.08, D=2, xd=1.05. exciter AVRTypeII: Ta=0.02, Tf=1, Ke=1, Tr=0.001, Ka=20, Kf=0.001, Te=1.98, vrmin=0, vrmax=4.38. governor TGOV1: wref0=1, R=0.05, VMAX=1.2, VMIN=0, T1=0.1, T2=1, T3=2.1, Dt=0.

Generator at bus 6. machine Order6: fn=60, D=2, Sn=2.5e+07, xd=1.25, xq=1.22, x1d=0.232, x1q=0.715, x2d=0.12, x2q=0.12, T1d0=4.75, T1q0=1.5, T2d0=0.06, T2q0=0.21, M=10.12, Vn=13800, ra=0.0041. exciter AVRTypeII: Ta=0.02, Tf=1, Ke=1, Tr=0.001, Ka=20, Kf=0.001, Te=0.7, vrmin=1.395, vrmax=6.81. governor TGOV1: wref0=1, R=0.05, VMAX=1.05, VMIN=0.3, T1=0.05, T2=1, T3=2.1, Dt=0.

Generator at bus 8. machine Order6: fn=60, D=2, Sn=2.5e+07, Vn=18000, xd=1.25, xq=1.22, x1d=0.232, x1q=0.715, x2d=0.12, x2q=0.12, T1d0=4.75, T1q0=1.5, T2d0=0.06, T2q0=0.21, M=10.12, ra=0.0041. exciter AVRTypeII: Ta=0.02, Tf=1, Ke=1, Tr=0.001, Ka=20, Kf=0.001, Te=0.7, vrmin=1.395, vrmax=6.81. governor TGOV1: wref0=1, R=0.05, VMAX=1.05, VMIN=0.3, T1=0.05, T2=1, T3=2.1, Dt=0.

## IEEE 39-bus

Generator at bus 30. machine GENROU: Sn=1040, Vn=34.5, fn=60, D=0, M=8.4, ra=0.0014, xl=0.125, xd1=0.31, kp=0, kw=0, S10=0, S12=0, xd=1, xq=0.69, xd2=0.00792, xq1=0.31, xq2=0.00792, Td10=10.2, Td20=0.03, Tq10=1.5, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.06, TC=0, TB=0, TE=0.25, TF1=1.3, KF1=0.23, KA=10.1, KE=-0.05, VRMAX=8, VRMIN=-8, E1=1.7, SE1=0.5, E2=3, SE2=2. governor TGOV1N: wref0=1, R=0.05, VMAX=1.01, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 31. machine GENROU: Sn=836, Vn=34.5, fn=60, D=0, M=6.06, ra=0.027, xl=0.35, xd1=0.697, kp=0, kw=0, S10=0, S12=0, xd=2.95, xq=2.82, xd2=0.29779, xq1=0.697, xq2=0.29779, Td10=6.56, Td20=0.03, Tq10=1.5, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.05, TC=0, TB=0, TE=0.41, TF1=1.3, KF1=0.23, KA=10.1, KE=-0.05, VRMAX=5.2, VRMIN=-5, E1=3, SE1=0.66, E2=4, SE2=0.88. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 32. machine GENROU: Sn=843.7, Vn=21, fn=60, D=0, M=7.16, ra=0.00386, xl=0.304, xd1=0.531, kp=0, kw=0, S10=0, S12=0, xd=2.495, xq=2.37, xd2=0.02566, xq1=0.531, xq2=0.02566, Td10=5.7, Td20=0.03, Tq10=1.5, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.06, TC=0, TB=0, TE=0.5, TF1=1.3, KF1=0.23, KA=10.1, KE=-0.02, VRMAX=5, VRMIN=-5, E1=3, SE1=0.13, E2=4, SE2=0.34. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 33. machine GENROU: Sn=1174.8, Vn=21, fn=60, D=0, M=5.72, ra=0.00222, xl=0.295, xd1=0.436, kp=0, kw=0, S10=0, S12=0, xd=2.62, xq=2.58, xd2=0.00803, xq1=0.436, xq2=0.00803, Td10=5.69, Td20=0.03, Tq10=1.5, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.06, TC=0, TB=0, TE=0.5, TF1=1.3, KF1=0.23, KA=10.1, KE=-0.05, VRMAX=5, VRMIN=-5, E1=3, SE1=0.08, E2=4, SE2=0.31. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 34. machine GENROU: Sn=1080.2, Vn=15.5, fn=60, D=0, M=5.2, ra=0.0014, xl=0.54, xd1=1.32, kp=0, kw=0, S10=0, S12=0, xd=6.7, xq=6.2, xd2=0.00571, xq1=1.32, xq2=0.00571, Td10=5.4, Td20=0.03, Tq10=0.44, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.785, TF1=1.3, KF1=0.23, KA=40, KE=-0.04, VRMAX=9.9, VRMIN=-9.9, E1=3, SE1=0.03, E2=4, SE2=0.91. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 35. machine GENROU: Sn=1085.7, Vn=15.5, fn=60, D=0, M=6.96, ra=0.0615, xl=0.224, xd1=0.5, kp=0, kw=0, S10=0, S12=0, xd=2.54, xq=2.41, xd2=0.46538, xq1=0.5, xq2=0.46538, Td10=7.3, Td20=0.03, Tq10=0.4, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.471, TF1=1.3, KF1=0.23, KA=10.1, KE=1, VRMAX=5, VRMIN=-5, E1=3, SE1=0.08, E2=4, SE2=0.25. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 36. machine GENROU: Sn=1025.2, Vn=12.5, fn=60, D=0, M=5.28, ra=0.00268, xl=0.322, xd1=0.49, kp=0, kw=0, S10=0, S12=0, xd=2.95, xq=2.92, xd2=0.02141, xq1=0.49, xq2=0.02141, Td10=5.66, Td20=0.03, Tq10=1.5, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.73, TF1=1.3, KF1=0.23, KA=40, KE=1, VRMAX=6.5, VRMIN=-6.5, E1=3, SE1=0.03, E2=4, SE2=0.74. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 37. machine GENROU: Sn=970.2, Vn=12.5, fn=60, D=0, M=4.86, ra=0.00686, xl=0.28, xd1=0.57, kp=0, kw=0, S10=0, S12=0, xd=2.9, xq=2.8, xd2=0.06076, xq1=0.57, xq2=0.06076, Td10=6.7, Td20=0.03, Tq10=0.41, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.528, TF1=1.3, KF1=0.23, KA=10.1, KE=-0.05, VRMAX=5, VRMIN=-5, E1=3, SE1=0.09, E2=4, SE2=0.28. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 38. machine GENROU: Sn=1684.1, Vn=34.5, fn=60, D=0, M=6.9, ra=0.003, xl=0.298, xd1=0.57, kp=0, kw=0, S10=0, S12=0, xd=2.106, xq=2.05, xd2=0.01174, xq1=0.57, xq2=0.01174, Td10=4.79, Td20=0.03, Tq10=1.96, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.95, TF1=1.3, KF1=0.23, KA=40, KE=1, VRMAX=9.9, VRMIN=-9.9, E1=3, SE1=0.03, E2=4, SE2=0.85. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.

Generator at bus 39. machine GENROU: Sn=1199, Vn=345, fn=60, D=0, M=100, ra=0.001, xl=0.03, xd1=0.06, kp=0, kw=0, S10=0, S12=0, xd=0.2, xq=0.19, xd2=0.0026, xq1=0.06, xq2=0.0026, Td10=7, Td20=0.03, Tq10=0.7, Tq20=0.04. exciter IEEEX1: TR=0, TA=0.02, TC=0, TB=0, TE=0.95, TF1=1.3, KF1=0.23, KA=10.1, KE=1, VRMAX=9.9, VRMIN=-9.9, E1=3, SE1=0.03, E2=4, SE2=0.85. governor TGOV1N: wref0=1, R=0.05, VMAX=1.05, VMIN=0.1, T1=0.05, T2=1, T3=2.1, Dt=0. pss IEEEST: A1=0, A2=0, A3=0, A4=0, A5=0, A6=0, T1=0, T2=0, T3=0, T4=0.75, T5=1, T6=4.2, KS=-2, LSMAX=0.1, LSMIN=-0.1, VCU=0, VCL=0.
