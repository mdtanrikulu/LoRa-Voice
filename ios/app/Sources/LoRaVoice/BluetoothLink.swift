import CoreBluetooth
import Foundation
import LoRaVoiceModel

/// A Meshtastic radio over Bluetooth, as the firmware offers it: one characteristic to write messages to, one to
/// read them from, and one that says when there is something to read.
///
/// Everything here happens on the main thread, which is where the central manager is told to call back.
final class BluetoothLink: NSObject, RadioLink {
    static let service = CBUUID(string: "6BA1B218-15A8-461F-9FA8-5DCAE273EAFD")
    static let toRadio = CBUUID(string: "F75C76D2-129E-4DAD-A1DD-7866124401E7")
    static let fromRadio = CBUUID(string: "2C55E69E-4993-11ED-B878-0242AC120002")
    static let fromNum = CBUUID(string: "ED9DA18C-A800-4F66-A670-AA7547E34453")

    var report: ((LinkEvent) -> Void)?

    private var central: CBCentralManager?
    /// The radio to stay connected to, or nil if there is none.
    private var wanted: UUID?
    private var peripheral: CBPeripheral?
    private var toRadio: CBCharacteristic?
    private var fromRadio: CBCharacteristic?
    private var isUp = false
    private var wantsScan = false
    private var writes: [Data] = []
    private var isWriting = false
    private var isReading = false
    /// Something new arrived while a read was under way.
    private var readAgain = false

    /// Whether the user has allowed Bluetooth before, so that using it asks nothing.
    static var isAllowed: Bool {
        CBCentralManager.authorization == .allowedAlways
    }

    /// Begins to use Bluetooth. The first time, iOS asks the user whether the app may.
    func activate() {
        if central == nil {
            central = CBCentralManager(delegate: self, queue: nil)
        }
    }

    private var isOn: Bool {
        central?.state == .poweredOn
    }

    // MARK: - RadioLink

    func startScan() {
        activate()
        wantsScan = true
        if isOn {
            central?.scanForPeripherals(withServices: [BluetoothLink.service], options: nil)
        }
    }

    func stopScan() {
        wantsScan = false
        if isOn {
            central?.stopScan()
        }
    }

    func connect(to radio: UUID) {
        activate()
        drop()
        wanted = radio
        begin()
    }

    func restart() {
        let radio = wanted
        drop()
        wanted = radio
        begin()
    }

    func close() {
        drop()
        wanted = nil
    }

    func write(_ bytes: [UInt8]) {
        guard isUp else {
            return
        }
        writes.append(Data(bytes))
        writeNext()
    }

    // MARK: - The connection

    private func begin() {
        guard let central, isOn, let wanted, peripheral == nil else {
            return
        }
        guard let known = central.retrievePeripherals(withIdentifiers: [wanted]).first else {
            // This phone has forgotten the radio: it has to be found again.
            self.wanted = nil
            report?(.failed)
            return
        }
        peripheral = known
        known.delegate = self
        // Without a time limit: the radio is connected as soon as it is in reach.
        central.connect(known, options: nil)
    }

    /// Lets go of the radio without telling anybody.
    private func drop() {
        if let peripheral, let central, isOn {
            central.cancelPeripheralConnection(peripheral)
        }
        peripheral?.delegate = nil
        peripheral = nil
        endSession()
    }

    private func endSession() {
        toRadio = nil
        fromRadio = nil
        isUp = false
        writes = []
        isWriting = false
        isReading = false
        readAgain = false
    }

    /// The connection is gone, and is set up again as soon as the radio is in reach.
    private func lost() {
        let wasUp = isUp
        endSession()
        if wasUp {
            report?(.down)
        }
        if let peripheral, let central, isOn {
            central.connect(peripheral, options: nil)
        }
    }

    /// The radio cannot be used before the user does something.
    private func fail() {
        close()
        report?(.failed)
    }

    /// Something went wrong on a connection that was working: begin again.
    private func trouble(_ error: Error) {
        let code = (error as NSError).code
        let isRefused = (error as NSError).domain == CBATTErrorDomain
            && (code == CBATTError.Code.insufficientAuthentication.rawValue
                || code == CBATTError.Code.insufficientEncryption.rawValue
                || code == CBATTError.Code.insufficientAuthorization.rawValue)
        if isRefused {
            fail()
        } else if let peripheral, let central, isOn {
            central.cancelPeripheralConnection(peripheral)
        }
    }

    private func writeNext() {
        guard !isWriting, !writes.isEmpty, let peripheral, let toRadio else {
            return
        }
        isWriting = true
        peripheral.writeValue(writes.removeFirst(), for: toRadio, type: .withResponse)
    }

    /// Reads until the radio has nothing more.
    private func read() {
        guard let peripheral, let fromRadio else {
            return
        }
        if isReading {
            readAgain = true
            return
        }
        isReading = true
        peripheral.readValue(for: fromRadio)
    }
}

extension BluetoothLink: CBCentralManagerDelegate {
    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        let state: BluetoothState
        switch central.state {
        case .poweredOn: state = .on
        case .poweredOff: state = .off
        case .unauthorized: state = .notAllowed
        case .unsupported: state = .missing
        case .unknown, .resetting: state = .unknown
        @unknown default: state = .unknown
        }
        if state != .on {
            // What Bluetooth knew of the radio is of no use any more.
            peripheral?.delegate = nil
            peripheral = nil
            endSession()
        }
        report?(.bluetooth(state))
    }

    func centralManager(
        _ central: CBCentralManager,
        didDiscover peripheral: CBPeripheral,
        advertisementData: [String: Any],
        rssi RSSI: NSNumber
    ) {
        guard wantsScan else {
            return
        }
        let name = (advertisementData[CBAdvertisementDataLocalNameKey] as? String) ?? peripheral.name
        report?(.found(FoundRadio(id: peripheral.identifier, name: name, signal: RSSI.intValue)))
    }

    func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        guard peripheral === self.peripheral else {
            return
        }
        peripheral.discoverServices([BluetoothLink.service])
    }

    func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        guard peripheral === self.peripheral else {
            return
        }
        // Being out of reach is no failure, so this is something that trying again at once does not mend: the
        // radio has forgotten this phone, for example.
        fail()
    }

    func centralManager(
        _ central: CBCentralManager,
        didDisconnectPeripheral peripheral: CBPeripheral,
        error: Error?
    ) {
        guard peripheral === self.peripheral else {
            return
        }
        lost()
    }
}

extension BluetoothLink: CBPeripheralDelegate {
    func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        guard peripheral === self.peripheral else {
            return
        }
        guard let service = peripheral.services?.first(where: { $0.uuid == BluetoothLink.service }) else {
            // Not a Meshtastic radio.
            return fail()
        }
        let wanted = [BluetoothLink.toRadio, BluetoothLink.fromRadio, BluetoothLink.fromNum]
        peripheral.discoverCharacteristics(wanted, for: service)
    }

    func peripheral(
        _ peripheral: CBPeripheral,
        didDiscoverCharacteristicsFor service: CBService,
        error: Error?
    ) {
        guard peripheral === self.peripheral else {
            return
        }
        let found = service.characteristics ?? []
        guard let toRadio = found.first(where: { $0.uuid == BluetoothLink.toRadio }),
              let fromRadio = found.first(where: { $0.uuid == BluetoothLink.fromRadio }),
              let fromNum = found.first(where: { $0.uuid == BluetoothLink.fromNum })
        else {
            return fail()
        }
        self.toRadio = toRadio
        self.fromRadio = fromRadio
        // The radio wants an encrypted connection for this, so this is when iOS asks for the PIN.
        peripheral.setNotifyValue(true, for: fromNum)
    }

    func peripheral(
        _ peripheral: CBPeripheral,
        didUpdateNotificationStateFor characteristic: CBCharacteristic,
        error: Error?
    ) {
        guard peripheral === self.peripheral, characteristic.uuid == BluetoothLink.fromNum else {
            return
        }
        if error != nil {
            // The PIN was wrong, or the user did not enter one.
            return fail()
        }
        isUp = true
        report?(.up)
    }

    func peripheral(_ peripheral: CBPeripheral, didWriteValueFor characteristic: CBCharacteristic, error: Error?) {
        guard peripheral === self.peripheral, characteristic.uuid == BluetoothLink.toRadio else {
            return
        }
        isWriting = false
        if let error {
            return trouble(error)
        }
        writeNext()
        // The radio answers what was written by having something to read.
        read()
    }

    func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        guard peripheral === self.peripheral else {
            return
        }
        if characteristic.uuid == BluetoothLink.fromNum {
            // Only a sign that there is something to read. What it holds is of no interest.
            return read()
        }
        guard characteristic.uuid == BluetoothLink.fromRadio else {
            return
        }
        isReading = false
        if let error {
            return trouble(error)
        }
        let value = characteristic.value ?? Data()
        guard !value.isEmpty else {
            if readAgain {
                readAgain = false
                read()
            }
            return
        }
        report?(.received([UInt8](value)))
        read()
    }
}
