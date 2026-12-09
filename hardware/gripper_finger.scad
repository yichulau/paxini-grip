// Paxini-Grip gripper finger adapter (board 2): one GEN4 fingertip per jaw of a
// servo parallel-jaw gripper kit (Taobao 舵机夹爪 / 平行夹爪, MG996R class).
// Print 2 (mirror one). PETG, 0.2 mm, 40 % infill.
// Render: openscad -o gripper_finger.stl gripper_finger.scad

/* [Fingertip — ASSUMPTION, MEASURE] */
tip_w = 15.4; tip_l = 20.4; tip_depth = 9.0;
cable_w = 8.0; cable_h = 3.0;
/* [Jaw — ASSUMPTION: kit jaw is a flat plate with 2 x M3 holes 12 mm apart. MEASURE] */
jaw_hole_pitch = 12.0;
jaw_plate_t = 4.0;
m3 = 3.3;
/* [Finger] */
finger_h = 50;      // reach below the jaw so the tip clears the gripper body
wall = 3.0;
$fn = 40;

pad_w = tip_w + 2 * wall;
pad_l = tip_l + 2 * wall;
pad_t = tip_depth + 3;

difference() {
  union() {
    // vertical finger bolted to the jaw
    translate([-pad_w / 2, 0, 0]) cube([pad_w, jaw_plate_t, finger_h]);
    // sensor pocket block at the bottom, facing the other jaw (+y)
    translate([-pad_w / 2, 0, 0]) cube([pad_w, pad_t, pad_l]);
  }
  // fingertip socket opening toward the sample
  translate([-tip_w / 2, pad_t - tip_depth, (pad_l - tip_l) / 2]) cube([tip_w, tip_depth + 0.1, tip_l]);
  // cable exit upward
  translate([-cable_w / 2, pad_t - tip_depth + 1, pad_l - wall - 0.1]) cube([cable_w, cable_h, wall + 0.2]);
  // jaw mounting holes
  for (dz = [-1, 1])
    translate([0, -0.1, finger_h - 12 + dz * jaw_hole_pitch / 2]) rotate([-90, 0, 0]) cylinder(d = m3, h = jaw_plate_t + 0.2);
  // set-screw for the sensor body
  translate([pad_w / 2 + 0.1, pad_t - tip_depth / 2, pad_l / 2]) rotate([0, -90, 0]) cylinder(d = m3 * 0.85, h = wall + 0.2);
}
