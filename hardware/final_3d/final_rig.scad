// =============================================================================
// Paxini-Grip FINAL bread QA rig - parametric assembly model (OpenSCAD)
// Follows docs/final_design.md (PR #5).  Units: mm.  Z up; +Y = front (towards viewer).
//
// Parameters (-D name=value):
//   view        = "full"        assembled rig (+ handheld + spare board 2)
//               | "phase2"      assembled rig + phase-2 camera/ring light + gripper (translucent blue-grey)
//               | "exploded"    exploded assembly along assembly axes
//               | "head"        press-head close-up (strip, VHB, 2 tips, caps, board 1)
//               | "head_exploded"
//   part        = "all" | <part name>   export ONE part (for coloured GLB); see part_names
//   show_phase2 = true/false    include phase-2 items in full/exploded views (ghosted)
//   carriage_drop = 0           mm the carriage is lowered from the parked position
//
// Dimensions marked ASSUMED are not from a datasheet; measure the real part.
// =============================================================================

view = "full";
part = "all";
show_phase2 = false;
carriage_drop = 0;
$fn = 48;

/* ---------- Frame ---------- */
base_x = 200; base_y = 200; base_t = 6;          // base plate 200x200x6
foot_l = 200; ext = 20;                          // 2020 feet (2x 200 mm) under the base
post_l = 300;                                    // 2020 upright 300 mm
post_y0 = -95;                                   // upright stands at the back of the base

/* ---------- Slide module: NEMA17 + T8 lead screw, 100 mm stroke (ASSUMED envelope) ---------- */
slide_w = 60; slide_d = 28; slide_l = 200;       // ASSUMED body 60 wide x 28 deep x 200 long
slide_z0 = 64;                                   // bottom of slide body (above base top)
stroke = 100;
nema = 42.3; nema_l = 40;                        // NEMA17 42.3 mm square, 40 mm long (ASSUMED)
car_w = 50; car_d = 14; car_h = 60;               // ASSUMED carriage plate 50 x 14 x 60

/* ---------- Press head (Claude's mount) ---------- */
strip_l = 100; strip_w = 20; strip_t = 3;        // aluminium flat bar 3x20, cut 100
vhb_t = 2.3;                                     // 3M VHB 4991 thickness 2.3 mm (simulation value)
tip_w = 15.4; tip_l = 20.4; tip_h = 9;           // ASSUMED GEN4 DP-S2015 envelope; Claude guessed 27x16x13 - MEASURE
dome_d = 12; dome_h = 2.5;                       // ASSUMED black sensing dome
cap_d = 15; cap_t = 1.5;                         // ASSUMED food-safe silicone cap
tip_pitch = 30;                                  // 30 mm between the two tips (left-right)
board_w = 42; board_l = 42; board_t = 9;         // ASSUMED GEN4 board PXSR-STDOTO4B ~42x42x9

/* ---------- Platform & bread ---------- */
plat_x = 130; plat_y = 100; plat_t = 8;           // ASSUMED small food-safe cutting board
slice_x = 95; slice_y = 85; slice_t = 25;         // bread slice 25 mm
park_gap = 2;                                    // AACC pre-travel: park 2 mm above the slice

/* ---------- Electronics (ASSUMED envelopes) ---------- */
psu = [110, 78, 36];
elec = [90, 55, 2];                              // electronics plate with ESP32 + TMC2209 + expansion board
estop_d = 40;                                    // 22 mm mushroom head on a ~40 mm enclosure
hub = [80, 30, 16];

/* ---------- Handheld probe (board 3), from handheld_probe.scad ---------- */
hh_w = 50; hh_l = 120; hh_t = 22; hh_pitch = 22;

/* ---------- Phase 2 (optional) ---------- */
cam_post_l = 250; arm_l = 200;

// ---------------------------------------------------------------------------
// derived heights
z_base   = 2 * 0 + ext;                 // top of feet
z_base_t = ext + base_t;               // top of base plate
z_plat   = z_base_t + plat_t;           // top of platform
z_slice  = z_plat + slice_t;            // top of slice
z_cap_bot = z_slice + park_gap - carriage_drop;           // bottom of silicone caps (parked)
z_tip_bot = z_cap_bot + cap_t;
z_strip_bot = z_tip_bot + tip_h + vhb_t;
z_strip_top = z_strip_bot + strip_t;

post_y1 = post_y0 + ext;                 // front face of upright
slide_y0 = post_y1; slide_y1 = slide_y0 + slide_d;   // slide body front face
car_y0 = slide_y1; car_y1 = car_y0 + car_d;          // carriage front face
strip_y0 = car_y1; strip_y1 = car_y1 + strip_l;      // cantilevered strip -> front
tip_yc = strip_y1 - 12 - tip_l / 2;                  // tips near the free end of the strip

z_slide_top = slide_z0 + slide_l;
z_motor_top = z_slide_top + nema_l + 8;

// exploded offsets (per part group)
E  = view == "exploded" ? 1 : 0;
EH = view == "head_exploded" ? 1 : 0;
function ex(v) = E * v;

// phase-2 ghosting
p2_alpha = 0.45;
p2_col = [0.45, 0.62, 0.85];          // phase-2 = translucent blue-grey
module ghost() { color([p2_col[0], p2_col[1], p2_col[2], p2_alpha]) children(); }

// ---------------------------------------------------------------------------
// helpers
module rbox(s, r = 1.5) {
  hull() for (x = [r, s[0] - r], y = [r, s[1] - r], z = [r, s[2] - r])
    translate([x, y, z]) sphere(r = r);
}
module ext2020(len, axis = "z", col = [0.72, 0.74, 0.76]) {
  // 2020 extrusion with 6 mm slot on each face
  module prof() difference() {
    square([ext, ext], center = true);
    for (a = [0, 90, 180, 270]) rotate(a) translate([ext / 2 - 3, 0]) square([6.2, 6], center = true);
    circle(d = 4.2);
  }
  color(col)
  if (axis == "z") linear_extrude(len) prof();
  else if (axis == "y") rotate([-90, 0, 0]) linear_extrude(len) prof();
  else rotate([0, 90, 0]) linear_extrude(len) prof();
}

// ---------------------------------------------------------------------------
// parts
module feet() translate([0, 0, -ex(45)]) {
  for (x = [-75, 75]) translate([x, -foot_l / 2, ext / 2]) ext2020(foot_l, "y");   // profile is centred: lift to z 0..20
}
module base_plate() translate([0, 0, -ex(15)]) color([0.33, 0.35, 0.38])
  translate([-base_x / 2, -base_y / 2, ext]) cube([base_x, base_y, base_t]);

module upright() translate([0, -ex(110), 0]) {
  translate([0, post_y0 + ext / 2, z_base_t]) ext2020(post_l, "z");
  // corner brackets post -> base
  color([0.6, 0.62, 0.65]) for (x = [-10 - 20, 10]) translate([x, post_y1, z_base_t]) {
    cube([20, 3, 20]); cube([20, 20, 3]);
  }
}

module slide_module() translate([0, -ex(55), ex(30)]) {
  // body
  color([0.80, 0.81, 0.83]) translate([-slide_w / 2, slide_y0, slide_z0]) cube([slide_w, slide_d, slide_l]);
  // front channel / rail slots
  color([0.45, 0.47, 0.50]) translate([-slide_w / 2 + 6, slide_y1 - 0.5, slide_z0 + 4]) cube([slide_w - 12, 0.6, slide_l - 8]);
  // T8 lead screw on the front
  color([0.55, 0.56, 0.58]) translate([0, slide_y1 + 2, slide_z0 + 10]) cylinder(d = 8, h = slide_l - 16);
  // guide rods
  color([0.65, 0.66, 0.68]) for (x = [-20, 20]) translate([x, slide_y1 + 1, slide_z0 + 10]) cylinder(d = 8, h = slide_l - 16);
  // top end block + coupling + NEMA17
  color([0.25, 0.26, 0.28]) translate([-slide_w / 2, slide_y0, z_slide_top]) cube([slide_w, slide_d, 8]);
  color([0.2, 0.2, 0.2]) translate([-25, slide_y0 - 4, z_slide_top + 8 + (nema - slide_d) / 2 - 0])
    cube(0); // placeholder
  color([0.12, 0.12, 0.13]) translate([-nema / 2, slide_y0 + slide_d / 2 - nema / 2, z_slide_top + 8]) cube([nema, nema, nema_l]);
  // bottom end block
  color([0.25, 0.26, 0.28]) translate([-slide_w / 2, slide_y0, slide_z0 - 8]) cube([slide_w, slide_d, 8]);
}

z_car_bot = z_strip_bot - 34;   // strip bolts to the lower part of the carriage
module carriage() translate([0, -ex(55), ex(30)]) {
  // carriage = moving block on the slide face + front plate (ASSUMED 50 x 60 mm front plate)
  color([0.62, 0.64, 0.67]) translate([-20, slide_y1 - 6, z_car_bot + 8]) cube([40, 6, car_h - 16]);
  color([0.62, 0.64, 0.67]) translate([-car_w / 2, car_y0, z_car_bot]) cube([car_w, car_d, car_h]);
  // 2x M4 bolt heads through the front plate into the strip (visible from the front)
  color([0.25, 0.25, 0.27]) for (x = [-7, 7]) translate([x, car_y1, z_strip_bot + strip_t / 2]) rotate([-90, 0, 0]) cylinder(d = 6, h = 1.5);
  // 2x M4 bolt heads holding the strip
  color([0.3, 0.3, 0.32]) for (x = [-7, 7]) translate([x, car_y1 + 0.01, z_strip_bot + strip_t / 2]) {}
}

module home_switch() translate([ex(60), -ex(55), ex(90)]) {
  // KW12 lever microswitch on a small bracket at the TOP of travel (optional; ZERO works without)
  color([0.6, 0.62, 0.65]) translate([slide_w / 2, slide_y0 + 4, z_slide_top - 14]) cube([14, 20, 3]);
  color([0.1, 0.1, 0.1]) translate([slide_w / 2 + 2, slide_y0 + 8, z_slide_top - 11]) cube([10, 6, 20]);
  color([0.75, 0.75, 0.75]) translate([slide_w / 2 + 1, slide_y0 + 11, z_slide_top - 9]) rotate([0, -70, 0]) cube([16, 1, 0.6]);
}

// ---- press head ----
module al_strip() translate([0, ex(50), ex(85) + EH * 55]) color([0.84, 0.85, 0.87])
  translate([-strip_w / 2, strip_y0, z_strip_bot]) cube([strip_w, strip_l, strip_t]);

module tip_positions() { for (x = [-tip_pitch / 2, tip_pitch / 2]) translate([x, tip_yc, 0]) children(); }

module vhb() translate([0, ex(50), ex(50) + EH * 25]) color([0.80, 0.78, 0.70]) tip_positions()
  translate([-tip_w / 2, -tip_l / 2, z_strip_bot - vhb_t]) cube([tip_w, tip_l, vhb_t]);

module fingertips() translate([0, ex(50), ex(15) - EH * 5]) tip_positions() {
  color([0.15, 0.15, 0.16]) translate([-tip_w / 2, -tip_l / 2, z_tip_bot]) cube([tip_w, tip_l, tip_h]);
  // black sensing dome pointing down
  color([0.05, 0.05, 0.05]) translate([0, 0, z_tip_bot - dome_h]) cylinder(d1 = dome_d - 3, d2 = dome_d, h = dome_h);
}
module caps() translate([0, ex(50), -ex(20) - EH * 35]) color([0.93, 0.93, 0.88]) tip_positions()
  translate([0, 0, z_cap_bot]) cylinder(d = cap_d, h = cap_t + dome_h);

board1_z = z_strip_top;
module board1() translate([0, ex(50), ex(130) + EH * 70]) {
  by = strip_y1 - 30 - board_l / 2;
  color([0.10, 0.10, 0.11]) translate([-board_w / 2, by, board1_z]) cube([board_w, board_l, board_t]);
  // USB-C / connectors on the rear edge
  color([0.7, 0.7, 0.72]) translate([-5, by - 1.5, board1_z + 3]) cube([10, 1.6, 3.5]);
  for (x = [-13, 13]) color([0.85, 0.85, 0.8]) translate([x - 4, by + board_l - 0.2, board1_z + 2]) cube([8, 1.5, 4]);
  // label strip
  color([0.9, 0.9, 0.92]) translate([-12, by + 12, board1_z + board_t]) cube([24, 12, 0.2]);
}

// FPC cables: tips -> board 1. They leave the front face of each tip, bend up past the strip end and
// plug into the front edge of board 1.
module fpc() translate([0, ex(50) + EH * 30, ex(85) + EH * 55]) color([0.85, 0.55, 0.15]) tip_positions() {
  translate([-4, tip_l / 2 - 0.05, z_tip_bot + 2]) cube([8, 0.35, tip_h - 2]);
  translate([-4, tip_l / 2 - 0.05, z_tip_bot + tip_h - 0.35]) cube([8, strip_y1 + 1.2 - tip_yc - tip_l / 2, 0.35]);
  translate([-4, strip_y1 - tip_yc + 0.85, z_tip_bot + tip_h - 0.35]) cube([8, 0.35, z_strip_top + 4 - (z_tip_bot + tip_h - 0.35)]);
}


// ---- platform & bread ----
module platform() translate([ex(90), ex(110), 0]) {
  color([0.95, 0.94, 0.88]) translate([-plat_x / 2, tip_yc - plat_y / 2, z_base_t]) cube([plat_x, plat_y, plat_t]);
}
module bread() translate([ex(90), ex(110), ex(45)]) {
  color([0.84, 0.66, 0.40]) translate([0, tip_yc, z_plat]) linear_extrude(slice_t) offset(r = 8) square([slice_x - 16, slice_y - 16], center = true);
  // crust rim
  color([0.60, 0.38, 0.19]) translate([0, tip_yc, z_plat - 0.05]) linear_extrude(slice_t + 0.1)
    difference() { offset(r = 8) square([slice_x - 16, slice_y - 16], center = true);
                   offset(r = 8) square([slice_x - 26, slice_y - 26], center = true); }
}

// ---- electronics on the base (rear-left / rear-right), not on the carriage ----
elec_c = [-48, -73];   // electronics plate centre (x, y)
module electronics() translate([-ex(60), -ex(30), 0]) {
  color([0.85, 0.86, 0.88]) translate([elec_c[0] - 45, elec_c[1] - 27.5, z_base_t]) cube([90, 55, 2]);
  color([0.05, 0.25, 0.55]) translate([elec_c[0] - 41, elec_c[1] - 24.5, z_base_t + 2]) cube([82, 49, 1.6]);
  // ESP32 DevKit
  color([0.08, 0.08, 0.09]) translate([elec_c[0] - 37, elec_c[1] - 14, z_base_t + 3.6]) cube([52, 28, 4]);
  color([0.75, 0.75, 0.78]) translate([elec_c[0] - 41, elec_c[1] - 5, z_base_t + 4]) cube([8, 10, 3]);   // USB
  color([0.8, 0.8, 0.82]) translate([elec_c[0] - 24, elec_c[1] - 8, z_base_t + 7.6]) cube([18, 16, 2]);  // shield can
  // TMC2209 in socket, right side of expansion board
  color([0.1, 0.1, 0.12]) translate([elec_c[0] + 20, elec_c[1] - 19, z_base_t + 8]) cube([15, 20, 12]);
  color([0.7, 0.72, 0.75]) translate([elec_c[0] + 20, elec_c[1] - 19, z_base_t + 20]) cube([15, 20, 6]);   // heatsink
}
module psu_12v() translate([ex(60), -ex(30), 0]) {
  color([0.70, 0.71, 0.73]) translate([18, -98, z_base_t]) cube([80, 62, 36]);
  for (i = [0 : 5]) color([0.25, 0.25, 0.27]) translate([26 + i * 12, -36.1, z_base_t + 24]) cube([7, 0.2, 6]);  // vents
  for (i = [0 : 2]) color([0.85, 0.8, 0.4]) translate([26 + i * 10, -36.1, z_base_t + 8]) cube([5, 0.3, 8]);     // terminals
}
module estop() translate([ex(60), ex(60), 0]) {
  ex_x = 56; ex_y = 62;
  color([0.92, 0.78, 0.1]) translate([ex_x, ex_y, z_base_t]) cube([40, 34, 45]);
  color([0.85, 0.05, 0.05]) translate([ex_x + 20, ex_y + 17, z_base_t + 45]) cylinder(d1 = 22, d2 = 32, h = 14);
}
module usb_hub() translate([-ex(60), ex(60), 0]) {
  color([0.2, 0.2, 0.22]) translate([-98, 36, z_base_t]) cube([30, 60, 16]);
  for (i = [0 : 3]) color([0.05, 0.05, 0.05]) translate([-68.1, 42 + i * 13, z_base_t + 5]) cube([0.2, 9, 5]);
}

// ---- handheld baker probe (board 3) beside the rig, right ----
hh_c = [156, 10];
module handheld() translate([hh_c[0] + ex(110), hh_c[1] + ex(30), 0]) {
  translate([0, 0, hh_t / 2]) color([0.95, 0.55, 0.15]) import("../handheld_probe.stl");
  // 2 GEN4 tips at the nose, pads facing up (probe laid on the table)
  color([0.12, 0.12, 0.13]) for (s = [-1, 1]) translate([s * hh_pitch / 2 - tip_w / 2, -tip_l, hh_t - tip_h])
    cube([tip_w, tip_l, tip_h + 0.3]);
  color([0.04, 0.04, 0.04]) for (s = [-1, 1]) translate([s * hh_pitch / 2, -tip_l / 2, hh_t]) cylinder(d1 = dome_d, d2 = dome_d - 3, h = dome_h);
  // USB cable from the tail
  color([0.1, 0.1, 0.1]) translate([0, hh_l, hh_t / 2]) rotate([-90, 0, 0]) cylinder(d = 5, h = 35);
}
// spare board 2 + its 2 spare tips (left side)
spare_c = [-150, -10];
module spare_board2() translate([spare_c[0] - ex(110), spare_c[1] + ex(20), 0]) {
  color([0.10, 0.10, 0.11]) translate([-board_w / 2, -board_l / 2, 0]) cube([board_w, board_l, board_t]);
  color([0.9, 0.9, 0.92]) translate([-12, -6, board_t]) cube([24, 12, 0.2]);
  color([0.75, 0.75, 0.78]) translate([-5, board_l / 2 - 0.1, 3]) cube([10, 1.6, 3.5]);
  color([0.12, 0.12, 0.13]) for (i = [0, 1]) translate([-34 + i * 24, 32, 0]) cube([tip_w, tip_l, tip_h]);
  color([0.04, 0.04, 0.04]) for (i = [0, 1]) translate([-34 + i * 24 + tip_w / 2, 32 + tip_l / 2, tip_h]) cylinder(d1 = dome_d, d2 = dome_d - 3, h = dome_h);
}

// ---- phase 2 (optional): camera + ring light on a 2nd 2020 upright (rear-right), servo gripper (left) ----
module phase2_camera() {
  gc = [p2_col[0], p2_col[1], p2_col[2], p2_alpha];
  cp_x = 88; cp_y = -88;                 // 2nd upright, rear-right corner
  arm_top = z_base_t + cam_post_l + 200; // top of 2nd upright (camera well above the motor)
  translate([cp_x, cp_y, z_base_t]) ext2020(cam_post_l + 200, "z", gc);
  translate([cp_x, cp_y - ext / 2, arm_top - ext]) ext2020(tip_yc - cp_y + ext, "y", gc);   // arm forward
  translate([0, tip_yc - ext / 2, arm_top - ext]) ext2020(cp_x + ext / 2, "x", gc);          // arm inward
  ghost() {
    translate([-18, tip_yc - 18, arm_top - ext - 38]) cube([36, 36, 34]);            // camera body
    translate([0, tip_yc, arm_top - ext - 46]) cylinder(d = 24, h = 8);              // lens
    translate([0, tip_yc, arm_top - ext - 54]) rotate_extrude() translate([58, 0]) square([12, 8]);  // ring light
  }
}
module phase2_gripper() {
  ghost() {
    gx = -96; gy = 8;             // body on the left edge; jaws reach right toward the press axis
    translate([gx, gy, z_base_t]) cube([34, 46, 42]);
    for (y = [gy + 1, gy + 35]) translate([gx + 34, y, z_base_t + 12]) cube([10, 10, 42]);
    translate([gx + 44, gy + 1, z_base_t + 20]) cube([8, 5, 22]);   // fingertip on left jaw (hidden)
    translate([gx + 44, gy + 35, z_base_t + 20]) cube([8, 5, 22]);
  }
}

// ---------------------------------------------------------------------------
// assemble
module P(name) { if (part == "all" || part == name) children(); }
module assembly() {
  P("feet") feet();
  P("base_plate") base_plate();
  P("upright") upright();
  P("slide_module") slide_module();
  P("carriage") carriage();
  P("home_switch") home_switch();
  P("al_strip") al_strip();
  P("vhb") vhb();
  P("fingertips") fingertips();
  P("caps") caps();
  P("board1") board1();
  P("fpc") fpc();
  P("platform") platform();
  P("bread") bread();
  P("electronics") electronics();
  P("psu") psu_12v();
  P("estop") estop();
  P("usb_hub") usb_hub();
}
module head_only() {
  // carriage front portion + strip + vhb + tips + caps + board
  P("carriage") carriage();
  P("al_strip") al_strip();
  P("vhb") vhb();
  P("fingertips") fingertips();
  P("caps") caps();
  P("board1") board1();
  P("fpc") fpc();
  P("bread") if (view == "head") translate([0, 0, 0]) color([0,0,0,0]) {}
}

if (view == "full" || view == "phase2" || view == "exploded") {
  assembly();
  P("handheld") handheld();
  P("spare_board2") spare_board2();
  if (show_phase2 || view == "phase2") { P("phase2_camera") phase2_camera(); P("phase2_gripper") phase2_gripper(); }
} else if (view == "head" || view == "head_exploded") {
  head_only();
}

echo(str("z_base_top=", z_base_t, " z_platform_top=", z_plat, " z_slice_top=", z_slice,
         " z_cap_bottom(parked)=", z_cap_bot, " z_strip_top=", z_strip_top,
         " z_motor_top=", z_motor_top, " post_top=", z_base_t + post_l, " tip_yc=", tip_yc));
