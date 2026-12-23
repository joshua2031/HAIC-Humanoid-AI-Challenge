# Robot AI Final Project

### Mission 1 · Navigate to a Target
The robot estimates its position and heading by matching LiDAR scans to mapped walls and tracking rotation with the IMU.  
A* plans a route to the target that keeps the robot clear of walls and obstacles.

### Mission 2 · Find the Cone
An HSV color filter isolates cones of the requested color in the camera image.  
The robot uses depth measurements to locate the cone and stops in the marked area in front of it.

### Mission 3 · Cross the Gaps
The robot uses LiDAR to locate the edges, jumps across three gaps, and walks around the other two via side paths.  
CMA-ES optimizes the jump trajectory, and ridge regression predicts the landing state so the robot can adjust its posture.

### Mission 4 · Find the Classroom
A linear classifier identifies each room from CLIP features extracted from doorway images.  
If two rooms are identified with confidence, the robot infers the third by elimination. Otherwise, it takes another look.

### Mission 5 · Place a Pencil in the Holder
The robot locates the pencil and holder in camera images and sets a target gripper pose for each step.  
A Cartesian policy trained by behavior cloning on synthetic demonstrations moves the arm. Visual feedback guides the pencil tip into the holder.

### Mission 6 · Score a Goal
The robot locates the ball and predicts the goalkeeper’s movement to decide where and when to shoot.  
An MLP trained to imitate an optimized kick adjusts joint angles using sensor feedback for a single shot.
