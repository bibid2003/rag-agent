# GX-200 Gantry Robot — Troubleshooting

Fault E01 (following error): the axis position differs from the command by more than 2 mm. Common causes are an overloaded axis, a loose belt, or PID gains set too high. Check belt tension and reduce the payload.

Fault E02 (limit switch): a limit switch triggered outside homing. Jog the axis away from the switch in manual mode and clear the fault.

Fault E07 (encoder): the controller lost the encoder signal. Check the encoder cable connector at the motor and look for damage where the cable runs through the drag chain.

If the robot oscillates or buzzes when holding position, the derivative gain is usually too high or the proportional gain is too aggressive. Reduce Kd in steps of 0.01.

If the controller does not respond on the network, ping 192.168.1.50 and check that your PC is on the same subnet.
