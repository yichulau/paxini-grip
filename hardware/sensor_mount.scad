// Paxini-Grip probe head: holds 3 x DP-S2015-Elite fingertips pad-down in a row.
// Parametric — MEASURE YOUR FINGERTIPS and edit the ASSUMPTION values below.
// Print in PETG (or PLA), 0.2 mm layers, 40 % infill, pad side facing the bed.
// Render: openscad -o sensor_mount.stl sensor_mount.scad

/* [Fingertip body — ASSUMPTION: ~15 mm wide (S2015 = 20 x 15 mm class)] */
tip_w      = 15.4;   // socket width  (sensor width + 0.4 clearance)
tip_l      = 20.4;   // socket length (sensor length + 0.4 clearance)
tip_depth  = 9.0;    // how deep the sensor body sits in the socket
pad_proud  = 4.0;    // how far the sensing dome sticks out below the head (not modelled, info)
cable_w    = 8.0;    // FPC / cable exit slot width
cable_h    = 3.0;

/* [Layout] */
n_tips     = 3;
pitch      = 28.0;   // centre-to-centre spacing between fingertips
wall       = 3.0;
body_h     = tip_depth + 4.0;

/* [Carriage mount — standard 42-stepper T8 slide modules use 4 x M4 on a 20 x 20 / 30 x 30 grid] */
plate_w    = 40;
plate_h    = 40;
plate_t    = 5;
mount_grid = 20;     // hole spacing (set 30 for some slides)
m4         = 4.4;
m3         = 3.3;

$fn = 40;
bar_len = (n_tips - 1) * pitch + tip_w + 2 * wall + 6;
bar_w   = tip_l + 2 * wall;

module socket(x) {
  translate([x - tip_w / 2, -tip_l / 2, -0.01]) cube([tip_w, tip_l, tip_depth + 0.01]);
  // cable exit toward -y (front; the carriage plate is at +y)
  translate([x - cable_w / 2, -tip_l / 2 - wall - 1, tip_depth - cable_h]) cube([cable_w, wall + 2, cable_h + 0.01]);
  // front M3 clamp screw, below the cable slot (use a nylon-tipped screw or a TPU pad!)
  translate([x, -bar_w / 2 - 1, tip_depth / 3]) rotate([-90, 0, 0]) cylinder(d = m3 * 0.85, h = wall + 2);
}

module bar() {
  difference() {
    translate([-bar_len / 2, -bar_w / 2, 0]) cube([bar_len, bar_w, body_h]);
    for (i = [0 : n_tips - 1]) socket((i - (n_tips - 1) / 2) * pitch);
    // lightening slots between sockets
    for (i = [0 : n_tips - 2]) translate([(i - (n_tips - 2) / 2) * pitch - 2, -bar_w / 2 + wall, body_h - 3]) cube([4, bar_w - 2 * wall, 3.01]);
  }
}

module carriage_plate() {
  // vertical plate that bolts to the slide carriage, rising from the bar's back edge
  difference() {
    translate([-plate_w / 2, bar_w / 2 - plate_t, 0]) cube([plate_w, plate_t, body_h + plate_h]);
    for (dx = [-1, 1], dz = [-1, 1])
      translate([dx * mount_grid / 2, bar_w / 2 + 1, body_h + plate_h / 2 + dz * mount_grid / 2])
        rotate([90, 0, 0]) cylinder(d = m4, h = plate_t + 2);
  }
  // gussets
  for (dx = [-1, 1]) translate([dx * (plate_w / 2 - 3) - 1.5, bar_w / 2 - plate_t - 12, body_h])
    hull() { cube([3, 12, 0.1]); translate([0, 12, 0]) cube([3, 0.1, 18]); }
}

// Sockets open DOWNWARD (z=0 is the pad face). Flip for printing if you like.
bar();
carriage_plate();

// Optional: a reference "AACC-style" flat 36 mm probe for side-by-side comparison
module flat_probe_36() {
  difference() {
    cylinder(d = 36, h = 6);
    translate([0, 0, -1]) cylinder(d = m4, h = 8);
  }
}
// translate([0, 60, 0]) flat_probe_36();
