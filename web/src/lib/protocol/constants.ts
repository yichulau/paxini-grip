/**
 * Byte-exact constants for the PaXini GEN4/GEN3 High-Speed Communication Board
 * (PXSR-STDOTO4B / Paxini__Adapter ADAPTER_FW02.40).
 *
 * Verified against `paxini_grip/protocol.py`, `paxini_grip/worker_hardware.py`,
 * `paxini_grip/sensor.py`, and `paxini_sdk` 0.1.0 (`registers.py`, `protocol.py`,
 * `boards/high_speed.py`).
 */

export const DEFAULT_BAUDRATE = 921600;
export const FORCE_SCALE_N = 0.1;

export const REQ_HEAD: readonly [number, number] = [0x55, 0xaa];
export const RESP_HEAD: readonly [number, number] = [0xaa, 0x55];
export const AUTO_PUSH_HEAD: readonly [number, number] = [0xaa, 0x56];

// High-Speed Communication Board function codes
export const HS_FC_READ = 0x03;
export const HS_FC_WRITE = 0x10;
export const HS_FC_CALIBRATE = 0x17;

// High-Speed Communication Board 16-bit registers
export const REG_VERSION = 0x0000;
export const REG_VERSION_LEN = 15;
export const REG_ACTIVE_BITMAP = 0x0010; // 4 bytes covering 28 module slots
export const REG_DATA_TYPE = 0x0016; // bit 0 = resultant, bit 1 = distributed
export const REG_AUTO_PUSH = 0x0017; // 0x01 enable, 0x00 disable
export const REG_SYSTEM_RESET = 0x0022;
export const REG_TOTAL_ERROR = 0x0023;
export const REG_POINT_COUNTS = 0x0030; // 28 * uint16 LE (56 bytes)
export const REG_POINT_COUNTS_LEN = 56;
export const REG_CALIBRATE_TRIGGER = 0x0002;

export const DATA_TYPE_RESULTANT = 0x01;
export const DATA_TYPE_DISTRIBUTED = 0x02;

export const GEN4_TAXELS_PER_FINGER = 85;
export const GEN3_TAXELS_PER_FINGER = 52;
export const DEFAULT_GEN4_RATE_HZ = 91.0;
export const DEFAULT_GEN3_RATE_HZ = 80.0;
export const DEFAULT_SATURATION_THRESHOLD_N = 25.4;

/**
 * 28 ordered module slots on the PaXini High-Speed Communication Board.
 * Index matches bit position in registers 0x0010..0x0013 (little-endian).
 */
export const MODULE_NAMES: readonly string[] = [
  "Thumb-Proximal", "Thumb-Middle", "Thumb-Tip", "Thumb-Nail",
  "Index-Proximal", "Index-Middle", "Index-Tip", "Index-Nail",
  "Middle-Proximal", "Middle-Middle", "Middle-Tip", "Middle-Nail",
  "Ring-Proximal", "Ring-Middle", "Ring-Tip", "Ring-Nail",
  "Little-Proximal", "Little-Middle", "Little-Tip", "Little-Nail",
  "Palm-1", "Palm-2", "Palm-3", "Palm-4",
  "Palm-5", "Palm-6", "Palm-7", "Palm-8",
] as const;

/**
 * USB VID/PID filters for Chrome/Edge Web Serial `navigator.serial.requestPort`.
 * Confirmed PaXini GEN4 adapter is GigaDevice USB CDC-ACM 28E9:018A, with
 * standard USB-serial bridges included as fallback filters.
 */
export const PAXINI_USB_VENDOR_ID = 0x28e9;
export const PAXINI_USB_PRODUCT_ID = 0x018a;

export interface WebSerialPortFilter {
  usbVendorId: number;
  usbProductId?: number;
}

export const PAXINI_WEB_SERIAL_FILTERS: readonly WebSerialPortFilter[] = [
  { usbVendorId: 0x28e9, usbProductId: 0x018a }, // PaXini GEN4 Adapter (GigaDevice CDC-ACM)
  { usbVendorId: 0x28e9 }, // GigaDevice USB-CDC fallback
  { usbVendorId: 0x0403 }, // FTDI FT232 / FT2232
  { usbVendorId: 0x10c4 }, // Silicon Labs CP210x
  { usbVendorId: 0x1a86 }, // WCH CH340 / CH341 / CH9102
  { usbVendorId: 0x067b }, // Prolific PL2303
  { usbVendorId: 0x0483 }, // STMicroelectronics VCP
];
