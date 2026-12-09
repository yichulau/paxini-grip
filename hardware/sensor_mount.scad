// Paxini-Grip press head (board 1): holds 2 x GEN4 DP-S2015-Elite fingertips side by side, pad-down.
// Two tips = firmness at two spots per press -> evenness (left vs right) in one stroke.
// Parametric — MEASURE YOUR FINGERTIPS and edit the ASSUMPTION values below.
// GEN4 DP-S2015-Elite is the same 20 x 15 mm class as GEN3; the pad is a taller dome.
// Print in PETG (or PLA), 0.2 mm layers, 40 % infill, pad side facing the bed.
// Render: openscad -o sensor_mount.stl sensor_mount.scad
// Preview: openscad --camera=0,40,40,50,0,40,280 --imgsize=1000,800 -o sensor_mount.png sensor_mount.scad

/* [Fingertip body — ASSUMPTION: S2015 = ~20 x 15 mm. MEASURE before printing.] */
tip_w      = 15.4;   // socket width  (sensor width + 0.4 clearance)
tip_l      = 20.4;   // socket length (sensor length + 0.4 clearance)
tip_depth  = 9.0;    // how deep the sensor body sits in the socket
pad_proud  = 5.0;    // GEN4 dome sticks out ~4–6 mm below the head (info only)
cable_w    = 8.0;    // FPC / DF53 cable exit slot width
cable_h    = 3.0;

/* [Layout] */
n_tips     = 2;      // board 1 carries 2 fingertips
pitch      = 30.0;   // centre-to-centre spacing; keep >= tip_w + 6 (30 mm fits a 50 mm cap pair)
wall       = 3.0;
body_h     = tip_depth + 4.0;

/* [Carriage mount — most 42-stepper T8 slide modules: 4 x M4 on 20 or 30 mm grid] */
plate_w    = 40;
plate_h    = 40;
plate_t    = 5;
mount_grid = 20;     // set 30 for some slides (measure the carriage!)
m4         = 4.4;
m3         = 3.3;

/* [Board clip — optional pocket for a ~40 mm GEN4 USB/serial adapter board] */
board_pocket = true;  // board 1 rides on the head so the two 130 mm FPCs reach
board_w = 42;
board_l = 42;
board_t = 8;

$fn = 48;
bar_len = (n_tips - 1) * pitch + tip_w + 2 * wall + 6;
bar_w   = tip_l + 2 * wall;

module socket(x) {
  translate([x - tip_w / 2, -tip_l / 2, -0.01]) cube([tip_w, tip_l, tip_depth + 0.01]);
  translate([x - cable_w / 2, -tip_l / 2 - wall - 1, tip_depth - cable_h])
    cube([cable_w, wall + 2, cable_h + 0.01]);
  translate([x, -bar_w / 2 - 1, tip_depth / 3]) rotate([-90, 0, 0])
    cylinder(d = m3 * 0.85, h = wall + 2);
}

module bar() {
  difference() {
    translate([-bar_len / 2, -bar_w / 2, 0]) cube([bar_len, bar_w, body_h]);
    for (i = [0 : n_tips - 1]) socket((i - (n_tips - 1) / 2) * pitch);
    for (i = [0 : n_tips - 2])
      translate([(i - (n_tips - 2) / 2) * pitch - 2, -bar_w / 2 + wall, body_h - 3])
        cube([4, bar_w - 2 * wall, 3.01]);
  }
}

module carriage_plate() {
  difference() {
    translate([-plate_w / 2, bar_w / 2 - plate_t, 0]) cube([plate_w, plate_t, body_h + plate_h]);
    for (dx = [-1, 1], dz = [-1, 1])
      translate([dx * mount_grid / 2, bar_w / 2 + 1, body_h + plate_h / 2 + dz * mount_grid / 2])
        rotate([90, 0, 0]) cylinder(d = m4, h = plate_t + 2);
  }
  for (dx = [-1, 1]) translate([dx * (plate_w / 2 - 3) - 1.5, bar_w / 2 - plate_t - 12, body_h])
    hull() { cube([3, 12, 0.1]); translate([0, 12, 0]) cube([3, 0.1, 18]); }
}

module board_holder() {
  // sits on the back of the carriage plate; holds one ~40 mm aluminium adapter board
  if (board_pocket)
    translate([-board_w / 2, bar_w / 2 + 2, body_h + 4])
      difference() {
        cube([board_w + 4, board_t + 4, board_l + 4]);
        translate([2, 2, 2]) cube([board_w, board_t + 3, board_l]);
      }
}

bar();
carriage_plate();
board_holder();
