import Foundation
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

final class AppModelTests: XCTestCase {
    private let radioId = Desk.radioId
    private let otherId = UUID(uuidString: "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE")!

    // MARK: Finding a radio

    func testANewAppHasNoRadioAndLooksForOneWhenAsked() {
        let desk = Desk(bluetooth: nil)
        XCTAssertNil(desk.model.chosen)
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertEqual(desk.model.bluetooth, .unknown)
        XCTAssertEqual(desk.model.status, "No radio chosen")
        XCTAssertFalse(desk.model.canSend)

        // Bluetooth has not answered yet, so the search waits for it.
        desk.model.lookForRadios()
        XCTAssertTrue(desk.model.isLooking)
        XCTAssertEqual(desk.link.asked, [])
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.startScan])

        desk.link.report?(.found(FoundRadio(id: otherId, name: "Far", signal: -90)))
        desk.link.report?(.found(FoundRadio(id: radioId, name: "Near", signal: -70)))
        XCTAssertEqual(desk.model.found.map(\.name), ["Near", "Far"])
        // A radio that is found again is the same radio, with its newer signal.
        desk.link.report?(.found(FoundRadio(id: otherId, name: "Far", signal: -40)))
        XCTAssertEqual(desk.model.found.map(\.name), ["Far", "Near"])
        XCTAssertEqual(desk.model.found.map(\.signal), [-40, -70])

        // Looking again starts with an empty list.
        desk.model.lookForRadios()
        XCTAssertEqual(desk.model.found, [])
        desk.model.stopLooking()
        XCTAssertFalse(desk.model.isLooking)
        XCTAssertEqual(desk.link.asked, [.startScan, .startScan, .stopScan])
        desk.model.stopLooking()
        XCTAssertEqual(desk.link.asked.count, 3)
    }

    func testWithoutBluetoothNothingIsLookedFor() {
        for state in [BluetoothState.off, .notAllowed, .missing] {
            let desk = Desk(bluetooth: state)
            desk.model.lookForRadios()
            XCTAssertEqual(desk.link.asked, [], "\(state)")
            XCTAssertNotNil(desk.model.status)
            XCTAssertNotEqual(desk.model.status, "No radio chosen")
        }
        XCTAssertEqual(Desk(bluetooth: .off).model.status, "Bluetooth is off. This phone finds radios over Bluetooth.")
    }

    // MARK: Connecting

    func testTheChosenRadioIsKeptAndConnected() {
        let desk = Desk()
        desk.model.lookForRadios()
        desk.link.report?(.found(FoundRadio(id: radioId, name: "Ann's radio", signal: -50)))
        desk.link.clear()
        desk.model.choose(desk.model.found[0])
        XCTAssertEqual(desk.link.asked, [.stopScan, .connect(radioId)])
        XCTAssertEqual(desk.model.chosen, SavedRadio(id: radioId, name: "Ann's radio"))
        XCTAssertEqual(desk.settings.radio, SavedRadio(id: radioId, name: "Ann's radio"))
        XCTAssertEqual(desk.model.radio, .connecting)
        XCTAssertEqual(desk.model.status, "Connecting to the radio. It has to be on and near.")
        XCTAssertFalse(desk.model.isLooking)

        // The radio is asked about itself as soon as Bluetooth has it.
        desk.link.report?(.up)
        XCTAssertEqual(desk.link.written, [.wantConfig(69420)])
        desk.answer()
        XCTAssertEqual(desk.link.written, [.wantConfig(69420), .heartbeat(nonce: 2), .wantConfig(69421)])
        XCTAssertEqual(desk.model.radio.localNode, annId)
        XCTAssertNil(desk.model.status)
        XCTAssertTrue(desk.model.canSend)
        XCTAssertEqual(desk.model.channel, RadioChannel(index: 0, name: nil, isPrimary: true))
        XCTAssertEqual(desk.model.people.map(\.id), [bobId])
        XCTAssertFalse(desk.model.isLicensed)

        // And it hears from the app every half minute from then on.
        desk.link.clear()
        desk.waker.advance(by: 2 * MeshClient.heartbeatInterval)
        XCTAssertEqual(desk.link.written, [.heartbeat(nonce: 3), .heartbeat(nonce: 4)])
    }

    func testTheRadioOfLastTimeIsConnectedWithoutAsking() {
        let desk = Desk(saved: SavedRadio(id: radioId, name: "Ann's radio"), bluetooth: nil)
        XCTAssertEqual(desk.model.chosen?.id, radioId)
        // Not before Bluetooth is there.
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.radio, .disconnected)
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        // Bluetooth says the same again, which is no reason to begin anew.
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testALostConnectionComesBackByItself() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.link.report?(.down)
        XCTAssertEqual(desk.model.radio, .reconnecting)
        XCTAssertEqual(desk.model.status, "Connection to the radio lost. Trying again.")
        XCTAssertFalse(desk.model.canSend)
        // The link connects again by itself, so the app asks for nothing.
        XCTAssertEqual(desk.link.asked, [])
        desk.link.report?(.up)
        XCTAssertEqual(desk.link.written, [.wantConfig(69420)])
        desk.answer()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testWithoutBluetoothTheRadioIsGoneUntilBluetoothIsBack() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.link.report?(.bluetooth(.off))
        XCTAssertEqual(desk.model.radio, .failed(.unreachable))
        XCTAssertEqual(desk.model.status, "Bluetooth is off. This phone finds radios over Bluetooth.")
        XCTAssertEqual(desk.link.asked, [.close])
        XCTAssertEqual(desk.model.chosen?.id, radioId)
        // Trying again is of no use before Bluetooth is back.
        desk.model.tryAgain()
        XCTAssertEqual(desk.link.asked, [.close])
        XCTAssertEqual(desk.model.radio, .failed(.unreachable))

        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.close, .connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testARadioThatCannotBeReachedCanBeTriedAgain() {
        let desk = Desk()
        desk.model.lookForRadios()
        desk.link.report?(.found(FoundRadio(id: radioId, name: nil, signal: -50)))
        desk.model.choose(desk.model.found[0])
        desk.link.report?(.failed)
        XCTAssertEqual(desk.model.radio, .failed(.unreachable))
        XCTAssertNotNil(desk.model.status)
        desk.link.clear()
        desk.model.tryAgain()
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
    }

    func testARadioWithOldFirmwareIsLetGoAndSaidSo() {
        let desk = Desk()
        desk.connect(firmware: "2.3.14")
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))
        XCTAssertEqual(desk.link.asked.last, .close)
        XCTAssertEqual(
            desk.model.status,
            "The firmware of the radio is too old. Update it with the Meshtastic app or web flasher."
        )
        // Bluetooth going off changes nothing about that, and asks for nothing.
        desk.link.clear()
        desk.link.report?(.bluetooth(.off))
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))
        XCTAssertEqual(desk.link.asked, [])
        desk.link.report?(.bluetooth(.unknown))
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.connect(firmware: "2.3.14")
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))

        // After the update the user tries again.
        desk.link.clear()
        desk.model.tryAgain()
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testARadioThatDoesNotAnswerIsConnectedAnew() {
        let desk = Desk()
        desk.model.lookForRadios()
        desk.link.report?(.found(FoundRadio(id: radioId, name: nil, signal: -50)))
        desk.model.choose(desk.model.found[0])
        desk.link.report?(.up)
        desk.link.clear()
        desk.waker.advance(by: MeshClient.handshakeSilence)
        XCTAssertEqual(desk.link.asked, [.restart])
        XCTAssertEqual(desk.model.radio, .connecting)
        desk.link.report?(.up)
        desk.answer()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testTheUserLetsGoOfTheRadioAndChoosesAnother() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.model.forgetRadio()
        XCTAssertNil(desk.model.chosen)
        XCTAssertNil(desk.settings.radio)
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertTrue(desk.link.asked.contains(.close))
        XCTAssertFalse(desk.link.asked.contains { if case .connect = $0 { return true } else { return false } })
        XCTAssertTrue(desk.model.people.isEmpty)
        // Nothing wakes an app without a radio.
        desk.link.clear()
        desk.waker.advance(by: 10 * MeshClient.heartbeatInterval)
        XCTAssertEqual(desk.link.written, [])

        desk.model.lookForRadios()
        desk.link.report?(.found(FoundRadio(id: otherId, name: "Other", signal: -60)))
        desk.model.choose(desk.model.found[0])
        XCTAssertEqual(desk.link.asked.last, .connect(otherId))
        XCTAssertEqual(desk.settings.radio?.id, otherId)
    }

    func testChoosingAnotherRadioWhileOneIsConnectedLetsGoOfTheFirst() {
        let desk = Desk()
        desk.connect()
        desk.model.lookForRadios()
        desk.link.report?(.found(FoundRadio(id: otherId, name: "Other", signal: -60)))
        desk.link.clear()
        desk.model.choose(desk.model.found[0])
        XCTAssertEqual(desk.link.asked, [.stopScan, .close, .connect(otherId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        XCTAssertTrue(desk.model.people.isEmpty)
    }

    // MARK: Messages

    func testWhatIsWrittenGoesToEveryoneAndItsFateIsShown() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.model.send("hello over the hills")
        let packet = desk.link.packets.first
        XCTAssertEqual(packet?.decoded?.payload, Array("hello over the hills".utf8))
        XCTAssertEqual(packet?.to, MeshWire.broadcast)
        XCTAssertEqual(desk.model.messages.map(\.text), ["hello over the hills"])
        XCTAssertEqual(desk.model.messages.first?.delivery, .sending)

        // Another node passed it on, which the radio takes as a confirmation.
        desk.feed(desk.routing(0, from: annId, for: packet!.id))
        XCTAssertEqual(desk.model.messages.first?.delivery, .heard)

        desk.feed(desk.text("and back", from: bobId))
        XCTAssertEqual(desk.model.messages.map(\.text), ["hello over the hills", "and back"])
        XCTAssertEqual(desk.model.messages.last?.from, bobId)
    }

    func testAMessageThatNothingIsHeardOfIsNotConfirmed() {
        let desk = Desk()
        desk.connect()
        desk.model.send("anybody")
        desk.waker.advance(by: MeshClient.ackTimeout)
        XCTAssertEqual(desk.model.messages.first?.delivery, .notConfirmed)
    }

    func testWithoutARadioAMessageGoesNowhereAndIsMarkedSo() {
        let desk = Desk()
        desk.model.send("nobody there")
        XCTAssertEqual(desk.model.messages.first?.delivery, .notSent)
        XCTAssertEqual(desk.link.written, [])
    }

    func testTheUserTalksToOneNodeAlone() {
        let desk = Desk()
        desk.connect()
        XCTAssertNil(desk.model.target)
        XCTAssertNil(desk.model.privacy)
        desk.model.talk(to: bobId)
        XCTAssertEqual(desk.model.target, bobId)
        XCTAssertEqual(desk.model.privacy, .encrypted)
        XCTAssertTrue(desk.model.canSend)
        desk.link.clear()
        desk.model.send("just between us")
        XCTAssertEqual(desk.link.packets.first?.to, bobId.raw)
        XCTAssertEqual(desk.model.messages.last?.to, bobId)
        desk.feed(desk.routing(0, from: bobId, for: desk.link.packets[0].id))
        XCTAssertEqual(desk.model.messages.last?.delivery, .received)

        desk.model.talk(to: nil)
        XCTAssertNil(desk.model.target)
    }

    func testANodeWhoseKeyTheRadioLacksCannotBeWrittenToAlone() {
        let desk = Desk()
        desk.connect(bobHasKey: false)
        desk.model.talk(to: bobId)
        XCTAssertEqual(desk.model.privacy, .noKey)
        XCTAssertFalse(desk.model.canSend)
        desk.model.talk(to: nil)
        XCTAssertTrue(desk.model.canSend)
    }

    func testARadioOfALicensedAmateurEncryptsNothing() {
        let desk = Desk()
        desk.connect(isLicensed: true, bobHasKey: false)
        XCTAssertTrue(desk.model.isLicensed)
        desk.model.talk(to: bobId)
        XCTAssertEqual(desk.model.privacy, .open)
        XCTAssertTrue(desk.model.canSend)
    }

    func testEveryChangeIsToldToTheScreens() {
        let desk = Desk()
        var before = desk.changes
        func changed() -> Bool {
            defer { before = desk.changes }
            return desk.changes > before
        }
        desk.model.lookForRadios()
        XCTAssertTrue(changed())
        desk.link.report?(.found(FoundRadio(id: radioId, name: nil, signal: -50)))
        XCTAssertTrue(changed())
        desk.model.choose(desk.model.found[0])
        XCTAssertTrue(changed())
        desk.link.report?(.up)
        desk.answer()
        XCTAssertTrue(changed())
        desk.feed(desk.text("hello", from: bobId))
        XCTAssertTrue(changed())
        desk.model.send("hi")
        XCTAssertTrue(changed())
        desk.model.talk(to: bobId)
        XCTAssertTrue(changed())
        desk.link.report?(.bluetooth(.off))
        XCTAssertTrue(changed())
        desk.model.forgetRadio()
        XCTAssertTrue(changed())
    }
}
