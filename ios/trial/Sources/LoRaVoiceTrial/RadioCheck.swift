// SPDX-License-Identifier: GPL-3.0-or-later
import Combine
import CoreBluetooth
import Foundation

/// A radio that answered the search.
struct FoundRadio: Identifiable {
    let id: UUID
    var name: String
    var signal: Int
}

/// Check 3: Bluetooth. It looks for Meshtastic radios, connects to the chosen one
/// and reads one value, which is when iOS asks for the PIN. It writes nothing to
/// the radio.
final class RadioCheck: NSObject, ObservableObject, CBCentralManagerDelegate, CBPeripheralDelegate {
    /// The service of a Meshtastic radio, and the three values that an app uses.
    static let service = CBUUID(string: "6BA1B218-15A8-461F-9FA8-5DCAE273EAFD")
    static let toRadio = CBUUID(string: "F75C76D2-129E-4DAD-A1DD-7866124401E7")
    static let fromRadio = CBUUID(string: "2C55E69E-4993-11ED-B878-0242AC120002")
    static let fromNum = CBUUID(string: "ED9DA18C-A800-4F66-A670-AA7547E34453")

    @Published private(set) var check = Check()
    @Published private(set) var radios: [FoundRadio] = []
    @Published private(set) var isBusy = false

    private var central: CBCentralManager?
    private var peripherals: [UUID: CBPeripheral] = [:]
    private var chosen: CBPeripheral?

    /// Looks for radios. The first call makes iOS ask for the permission.
    func start() {
        radios = []
        peripherals = [:]
        chosen = nil
        check = Check(state: .running, lines: [])
        isBusy = true
        if let central = central {
            centralManagerDidUpdateState(central)
        } else {
            note("Asking iOS for Bluetooth")
            central = CBCentralManager(delegate: self, queue: nil)
        }
    }

    func stop() {
        central?.stopScan()
        if let chosen = chosen {
            central?.cancelPeripheralConnection(chosen)
        }
        chosen = nil
        isBusy = false
        if check.state == .running {
            end(.failed, "Stopped before a radio answered")
        }
    }

    func connect(to id: UUID) {
        guard let central = central, let peripheral = peripherals[id] else {
            return
        }
        central.stopScan()
        chosen = peripheral
        peripheral.delegate = self
        check.state = .running
        isBusy = true
        note("Connecting to \(nameOf(peripheral))")
        central.connect(peripheral, options: nil)
    }

    // MARK: - The phone

    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        guard isBusy else {
            return
        }
        switch central.state {
        case .poweredOn:
            note("Bluetooth is on, looking for radios")
            central.scanForPeripherals(withServices: [RadioCheck.service], options: nil)
        case .poweredOff:
            end(.failed, "Bluetooth is switched off")
        case .unauthorized:
            end(.failed, "The app is not allowed to use Bluetooth")
        case .unsupported:
            end(.notPossible, "This device has no Bluetooth. A simulator has none.")
        case .resetting:
            note("Bluetooth is restarting")
        case .unknown:
            note("Waiting for Bluetooth")
        @unknown default:
            note("Bluetooth is in a state that the trial does not know")
        }
    }

    func centralManager(
        _ central: CBCentralManager,
        didDiscover peripheral: CBPeripheral,
        advertisementData: [String: Any],
        rssi RSSI: NSNumber
    ) {
        let advertised = advertisementData[CBAdvertisementDataLocalNameKey] as? String
        let name = peripheral.name ?? advertised ?? "Radio without a name"
        let found = FoundRadio(id: peripheral.identifier, name: name, signal: RSSI.intValue)
        if let index = radios.firstIndex(where: { $0.id == found.id }) {
            radios[index] = found
        } else {
            peripherals[peripheral.identifier] = peripheral
            radios.append(found)
            note("Found \(name), \(found.signal) dBm")
        }
    }

    func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        note("Connected, asking for its service")
        peripheral.discoverServices([RadioCheck.service])
    }

    func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        end(.failed, "Could not connect: \(textOf(error))")
    }

    func centralManager(
        _ central: CBCentralManager,
        didDisconnectPeripheral peripheral: CBPeripheral,
        error: Error?
    ) {
        if check.state == .running {
            end(.failed, "The radio disconnected: \(textOf(error))")
        }
    }

    // MARK: - The radio

    func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        let services = peripheral.services ?? []
        guard let service = services.first(where: { $0.uuid == RadioCheck.service }) else {
            end(.failed, "The radio does not offer the service of Meshtastic: \(textOf(error))")
            return
        }
        note("Service found, asking for its values")
        peripheral.discoverCharacteristics(
            [RadioCheck.toRadio, RadioCheck.fromRadio, RadioCheck.fromNum],
            for: service
        )
    }

    func peripheral(
        _ peripheral: CBPeripheral,
        didDiscoverCharacteristicsFor service: CBService,
        error: Error?
    ) {
        let found = service.characteristics ?? []
        let wanted = [RadioCheck.toRadio, RadioCheck.fromRadio, RadioCheck.fromNum]
        let count = wanted.filter { uuid in found.contains(where: { $0.uuid == uuid }) }.count
        note("\(count) of \(wanted.count) values found")
        guard let number = found.first(where: { $0.uuid == RadioCheck.fromNum }) else {
            end(.failed, "The value to read is missing: \(textOf(error))")
            return
        }
        note("Reading one value. iOS may ask for the PIN of the radio now.")
        peripheral.readValue(for: number)
    }

    func peripheral(
        _ peripheral: CBPeripheral,
        didUpdateValueFor characteristic: CBCharacteristic,
        error: Error?
    ) {
        if let error = error {
            end(.failed, "The radio refused the read: \(error.localizedDescription)")
        } else {
            let size = characteristic.value?.count ?? 0
            end(.passed, "The radio answered with \(size) bytes")
        }
    }

    // MARK: - Notes

    private func note(_ line: String) {
        check.lines.append(line)
    }

    private func end(_ state: Check.State, _ line: String) {
        check.lines.append(line)
        check.state = state
        isBusy = false
        central?.stopScan()
        if let chosen = chosen {
            central?.cancelPeripheralConnection(chosen)
        }
        chosen = nil
    }

    private func nameOf(_ peripheral: CBPeripheral) -> String {
        return peripheral.name ?? "the radio"
    }

    private func textOf(_ error: Error?) -> String {
        return error?.localizedDescription ?? "no reason given"
    }
}
