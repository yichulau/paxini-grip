// Paxini-Grip handheld baker probe (board 3): 2 GEN4 fingertips at the nose,
// the ~40 mm aluminium board inside the handle, USB cable out the tail.
// Two halves (split along X). Print both, pads facing up, PETG.
// Render: openscad -D half=0 -o handheld_probe.stl handheld_probe.scad
//         (half=0 = assembled preview, 1 = left shell, 2 = right shell)

half = 0;
/* [Fingertip — ASSUMPTION, MEASURE] */
tip_w = 15.4; tip_l = 20.4; tip_depth = 9.0;
pitch = 22;           // two tips side by side at the nose
/* [Board — ASSUMPTION ~40 x 40 x 8 mm, MEASURE] */
board_w = 42; board_l = 42; board_t = 9;
/* [Handle] */
handle_l = 120; handle_w = 50; handle_t = 22;
wall = 2.4; usb_d = 7;
$fn = 48;

nose_w = pitch + tip_w + 2 * wall;
nose_l = tip_l + 2 * wall;

module outer() {
  hull() {
    translate([-handle_w / 2, 0, -handle_t / 2]) cube([handle_w, handle_l, handle_t]);
    translate([-nose_w / 2, -nose_l, -handle_t / 2]) cube([nose_w, nose_l, handle_t]);
  }
}

module inner() {
  // board cavity
  translate([-board_w / 2, 30, -board_t / 2]) cube([board_w, board_l, board_t]);
  // FPC channel nose -> board
  translate([-10, -nose_l + tip_depth, -2]) cube([20, 30 + nose_l - tip_depth + 0.1, 4]);
  // fingertip sockets facing -Z (pads down when probing)
  for (s = [-1, 1]) translate([s * pitch / 2 - tip_w / 2, -nose_l + wall, -handle_t / 2 - 0.1])
    cube([tip_w, tip_l, tip_depth + 0.1]);
  // USB tail
  translate([0, handle_l - wall - 1, 0]) rotate([-90, 0, 0]) cylinder(d = usb_d, h = wall + 2);
  // finger grip grooves
  for (i = [0 : 3]) translate([-handle_w / 2 - 1, 70 + i * 10, handle_t / 2 - 1]) cube([handle_w + 2, 4, 2]);
  // M3 screw bosses through both halves
  for (p = [[-18, 15], [18, 15], [-18, 100], [18, 100]]) translate([p[0], p[1], -handle_t]) cylinder(d = 3.3, h = 2 * handle_t);
}

module probe() { difference() { outer(); inner(); } }

if (half == 0) probe();
else intersection() {
  probe();
  translate([half == 1 ? -200 : 0, -200, -200]) cube([200, 400, 400]);
}
