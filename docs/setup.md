# GX-200 Gantry Robot — Setup and Commissioning

Mount the frame on a level surface and check it with a spirit level; the frame must be level to within 0.5 mm per metre. Connect the controller to a 230 V single-phase supply protected by a 10 A type C breaker.

Homing: on power-up, select HOME on the pendant. The X axis moves to its negative limit switch first, then the Y axis. Homing takes about 20 seconds. The robot will not accept motion commands until both axes are homed.

The controller listens for commands on TCP port 5020 using a simple text protocol. Send "MOVE X120 Y45" to move to a position in millimetres and "STATUS" to read the current position and fault state. The default IP address is 192.168.1.50.

The position loop uses PID control. Default gains are Kp 8.0, Ki 0.4 and Kd 0.05. Tune Kp first, then Kd to reduce overshoot, and increase Ki last to remove steady-state error.
