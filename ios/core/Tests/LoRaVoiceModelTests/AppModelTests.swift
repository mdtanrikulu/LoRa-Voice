import Foundation
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

final class AppModelTests: XCTestCase {
    private let radioId = Desk.radioId
    private let otherId = UUID(uuidString: "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE")!
    private var other: FoundRadio { FoundRadio(id: otherId, name: "Other", signal: -60) }
    private var saved: SavedRadio { SavedRadio(id: radioId, name: "Ann's radio") }

    // MARK: Finding a radio

    func testANewAppHasNoRadioAndLooksForOneWhenAsked() {
        let desk = Desk(bluetooth: nil)
        XCTAssertNil(desk.model.chosen)
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertEqual(desk.model.bluetooth, .unknown)
        XCTAssertEqual(desk.model.trial, .idle)
        XCTAssertFalse(desk.model.isConnected)
        XCTAssertFalse(desk.model.isRadioLost)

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

        // Looking again starts with an empty list, unless the list is to stay.
        desk.model.lookForRadios(keepingFound: true)
        XCTAssertEqual(desk.model.found.count, 2)
        desk.model.lookForRadios()
        XCTAssertEqual(desk.model.found, [])
        desk.model.stopLooking()
        XCTAssertFalse(desk.model.isLooking)
        XCTAssertEqual(desk.link.asked, [.startScan, .startScan, .startScan, .stopScan])
        desk.model.stopLooking()
        XCTAssertEqual(desk.link.asked.count, 4)
    }

    func testWithoutBluetoothNothingIsLookedFor() {
        for state in [BluetoothState.off, .notAllowed, .missing] {
            let desk = Desk(bluetooth: state)
            desk.model.lookForRadios()
            XCTAssertEqual(desk.link.asked, [], "\(state)")
            // A radio cannot be tried out either, which the user is told at once.
            desk.model.tryOut(Desk.radio)
            XCTAssertEqual(desk.model.trial, .fails(Desk.radio, .unreachable), "\(state)")
            XCTAssertEqual(desk.link.asked, [.stopScan], "\(state)")
            XCTAssertNil(desk.model.chosen)
        }
    }

    // MARK: Trying a radio out

    func testARadioThatAnswersBecomesTheRadioOfTheApp() {
        let desk = Desk()
        desk.model.lookForRadios()
        desk.link.report?(.found(Desk.radio))
        desk.link.clear()
        desk.model.tryOut(desk.model.found[0])
        XCTAssertEqual(desk.link.asked, [.stopScan, .connect(radioId)])
        XCTAssertEqual(desk.model.trial, .connecting(Desk.radio))
        XCTAssertEqual(desk.model.radio, .connecting)
        XCTAssertFalse(desk.model.isLooking)
        // The radios that were found stay on the screen meanwhile.
        XCTAssertEqual(desk.model.found, [Desk.radio])
        // It is not the radio of the app before it has answered.
        XCTAssertNil(desk.model.chosen)
        XCTAssertNil(desk.settings.radio)

        // The radio is asked about itself as soon as Bluetooth has it.
        desk.link.report?(.up)
        XCTAssertEqual(desk.link.written, [.wantConfig(69420)])
        desk.answer()
        XCTAssertEqual(desk.link.written, [.wantConfig(69420), .heartbeat(nonce: 2), .wantConfig(69421)])
        XCTAssertEqual(desk.model.trial, .works(Desk.radio))
        XCTAssertEqual(desk.model.chosen, saved)
        XCTAssertEqual(desk.settings.radio, saved)
        XCTAssertEqual(desk.model.radio.localNode, annId)
        XCTAssertTrue(desk.model.isConnected)
        XCTAssertEqual(desk.model.channel, RadioChannel(index: 0, name: nil, isPrimary: true))
        XCTAssertEqual(desk.model.channels.map(\.index), [0, 1])
        XCTAssertEqual(desk.model.people.map(\.id), [bobId])
        XCTAssertFalse(desk.model.isLicensed)

        // The user goes on, and the connection stays as it is.
        desk.link.clear()
        desk.model.endTrial()
        XCTAssertEqual(desk.model.trial, .idle)
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.radio.localNode, annId)

        // And the radio hears from the app every half minute from then on.
        desk.waker.advance(by: 2 * MeshClient.heartbeatInterval)
        XCTAssertEqual(desk.link.written, [.heartbeat(nonce: 3), .heartbeat(nonce: 4)])
    }

    func testARadioThatCannotBeReachedIsNotKeptAndCanBeTriedAgain() {
        let desk = Desk()
        desk.model.tryOut(Desk.radio)
        desk.link.report?(.failed)
        XCTAssertEqual(desk.model.trial, .fails(Desk.radio, .unreachable))
        XCTAssertNil(desk.model.chosen)
        XCTAssertNil(desk.settings.radio)

        desk.link.clear()
        desk.model.tryOut(Desk.radio)
        XCTAssertEqual(desk.model.trial, .connecting(Desk.radio))
        XCTAssertEqual(desk.link.asked.last, .connect(radioId))
        desk.link.report?(.up)
        desk.answer()
        XCTAssertEqual(desk.model.trial, .works(Desk.radio))
        XCTAssertEqual(desk.model.chosen, saved)
    }

    func testARadioWithOldFirmwareIsNotKept() {
        let desk = Desk()
        desk.model.tryOut(Desk.radio)
        desk.link.report?(.up)
        desk.answer(firmware: "2.3.14")
        XCTAssertEqual(desk.model.trial, .fails(Desk.radio, .firmwareTooOld))
        XCTAssertEqual(desk.link.asked.last, .close)
        XCTAssertNil(desk.model.chosen)

        // The user chooses another radio. Nothing is left of the one that failed.
        desk.model.endTrial()
        XCTAssertEqual(desk.model.trial, .idle)
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertFalse(desk.link.asked.contains(.connect(otherId)))
        desk.waker.advance(by: 10 * MeshClient.heartbeatInterval)
        XCTAssertEqual(desk.model.radio, .disconnected)
    }

    func testBluetoothGoingOffEndsATrial() {
        let desk = Desk()
        desk.model.tryOut(Desk.radio)
        desk.link.report?(.up)
        desk.link.report?(.bluetooth(.off))
        XCTAssertEqual(desk.model.trial, .fails(Desk.radio, .unreachable))
        XCTAssertEqual(desk.link.asked.last, .close)
        // Bluetooth coming back does not try the radio again by itself: the user was told that it failed.
        desk.link.clear()
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.trial, .fails(Desk.radio, .unreachable))
    }

    func testGivingUpOnATrialLetsGoOfTheRadio() {
        let desk = Desk()
        desk.model.tryOut(Desk.radio)
        desk.link.report?(.up)
        desk.link.clear()
        desk.model.endTrial()
        XCTAssertEqual(desk.model.trial, .idle)
        XCTAssertEqual(desk.link.asked, [.close])
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertNil(desk.model.chosen)
        // What the radio still says is of no interest.
        desk.answer()
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertNil(desk.model.chosen)
    }

    func testAnotherRadioIsTriedOutWhileTheAppHasOne() {
        let desk = Desk()
        desk.connect()
        desk.model.lookForRadios()
        desk.link.report?(.found(other))
        desk.link.clear()
        desk.model.tryOut(other)
        // The phone talks to one radio at a time.
        XCTAssertEqual(desk.link.asked, [.stopScan, .close, .connect(otherId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        XCTAssertTrue(desk.model.people.isEmpty)
        // The radio of the app stays what it is until the other one has answered.
        XCTAssertEqual(desk.model.chosen, saved)

        desk.link.report?(.up)
        desk.answer()
        XCTAssertEqual(desk.model.trial, .works(other))
        XCTAssertEqual(desk.model.chosen, SavedRadio(id: otherId, name: "Other"))
        XCTAssertEqual(desk.settings.radio?.id, otherId)
    }

    func testAfterAnotherRadioFailedTheAppGoesBackToItsOwn() {
        let desk = Desk()
        desk.connect()
        desk.model.tryOut(other)
        desk.link.report?(.failed)
        XCTAssertEqual(desk.model.trial, .fails(other, .unreachable))
        XCTAssertEqual(desk.model.chosen, saved)
        // Not before the user has seen what became of it.
        XCTAssertFalse(desk.model.isConnected)
        desk.link.clear()
        desk.model.endTrial()
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
        XCTAssertEqual(desk.settings.radio, saved)

        // The same after giving up while the other one was still being tried.
        desk.model.tryOut(other)
        desk.link.clear()
        desk.model.endTrial()
        XCTAssertEqual(desk.link.asked, [.close, .connect(radioId)])
    }

    func testTryingTheRadioOfTheAppOutAsksForNothingNew() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.model.tryOut(Desk.radio)
        XCTAssertEqual(desk.model.trial, .works(Desk.radio))
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.radio.localNode, annId)
        desk.model.endTrial()
        XCTAssertEqual(desk.link.asked, [])
    }

    func testTheRadioInUseIsAmongThoseToChooseFrom() {
        let desk = Desk()
        desk.model.lookForRadios()
        desk.link.report?(.found(Desk.radio))
        XCTAssertNil(desk.model.radioInUse)
        XCTAssertEqual(desk.model.nearby, [Desk.radio])

        // Once it is connected a search finds it no more, and what was found of it before is out of date.
        desk.connect()
        let own = FoundRadio(id: radioId, name: "Ann's radio", signal: FoundRadio.unknownSignal)
        XCTAssertEqual(desk.model.radioInUse, saved)
        XCTAssertEqual(desk.model.nearby, [own])
        XCTAssertEqual(own.strength, 0)
        desk.model.lookForRadios()
        XCTAssertEqual(desk.model.nearby, [own])
        desk.link.report?(.found(other))
        XCTAssertEqual(desk.model.nearby, [own, other])

        // Choosing it is confirmed at once.
        desk.model.tryOut(desk.model.nearby[0])
        XCTAssertEqual(desk.model.trial, .works(own))
        desk.model.endTrial()
        XCTAssertEqual(desk.model.chosen, saved)

        // While another radio is tried out, and after the connection is lost, it is not in use.
        desk.model.tryOut(other)
        XCTAssertNil(desk.model.radioInUse)
        desk.model.endTrial()
        XCTAssertNil(desk.model.radioInUse)
        desk.connect()
        XCTAssertEqual(desk.model.radioInUse, saved)
        desk.link.report?(.down)
        XCTAssertNil(desk.model.radioInUse)
        XCTAssertEqual(desk.model.nearby, [other])
    }

    func testEndingATrialThatIsNotUnderWayChangesNothing() {
        let desk = Desk()
        var changes = desk.changes
        desk.model.endTrial()
        XCTAssertEqual(desk.changes, changes)
        XCTAssertEqual(desk.link.asked, [])

        // Neither with a radio: the screen that tries radios out says so whenever it is left.
        desk.connect()
        desk.link.clear()
        changes = desk.changes
        desk.model.endTrial()
        XCTAssertEqual(desk.changes, changes)
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testARadioIsTriedOutAfterTheRadioOfTheAppFailed() {
        let desk = Desk(saved: saved)
        desk.link.report?(.up)
        desk.answer(firmware: "2.3.14")
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))
        desk.link.clear()
        // What became of the radio before is not what becomes of this one.
        desk.model.tryOut(other)
        XCTAssertEqual(desk.model.trial, .connecting(other))
        XCTAssertEqual(desk.link.asked, [.connect(otherId)])
        desk.link.report?(.up)
        desk.answer()
        XCTAssertEqual(desk.model.trial, .works(other))
        XCTAssertEqual(desk.settings.radio?.id, otherId)
    }

    // MARK: The radio of the app

    func testTheRadioOfLastTimeIsConnectedWithoutAsking() {
        let desk = Desk(saved: saved, bluetooth: nil)
        XCTAssertEqual(desk.model.chosen?.id, radioId)
        // Not before Bluetooth is there.
        XCTAssertEqual(desk.link.asked, [])
        XCTAssertEqual(desk.model.radio, .disconnected)
        XCTAssertFalse(desk.model.isRadioLost)
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
        XCTAssertFalse(desk.model.isRadioLost)
        // Bluetooth says the same again, which is no reason to begin anew.
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
        XCTAssertEqual(desk.model.trial, .idle)
    }

    func testALostConnectionComesBackByItself() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.link.report?(.down)
        XCTAssertEqual(desk.model.radio, .reconnecting)
        XCTAssertTrue(desk.model.isRadioLost)
        XCTAssertFalse(desk.model.isConnected)
        // The link connects again by itself, so the app asks for nothing.
        XCTAssertEqual(desk.link.asked, [])
        desk.link.report?(.up)
        XCTAssertEqual(desk.link.written, [.wantConfig(69420)])
        // The names of those who wrote stay while the radio tells of them again.
        XCTAssertEqual(desk.model.nodes[bobId]?.name, "Bob")
        desk.answer()
        XCTAssertEqual(desk.model.radio.localNode, annId)
        XCTAssertFalse(desk.model.isRadioLost)
    }

    func testWithoutBluetoothTheRadioIsGoneUntilBluetoothIsBack() {
        let desk = Desk()
        desk.connect()
        desk.link.clear()
        desk.link.report?(.bluetooth(.off))
        XCTAssertEqual(desk.model.radio, .failed(.unreachable))
        XCTAssertTrue(desk.model.isRadioLost)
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
        let desk = Desk(saved: saved)
        desk.link.report?(.failed)
        XCTAssertEqual(desk.model.radio, .failed(.unreachable))
        XCTAssertTrue(desk.model.isRadioLost)
        desk.link.clear()
        desk.model.tryAgain()
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        XCTAssertEqual(desk.model.radio, .connecting)
    }

    func testARadioWhoseFirmwareGotTooOldIsLetGoAndSaidSo() {
        let desk = Desk(saved: saved)
        desk.link.report?(.up)
        desk.answer(firmware: "2.3.14")
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))
        XCTAssertEqual(desk.link.asked.last, .close)
        XCTAssertEqual(desk.model.chosen, saved)
        // Bluetooth going off changes nothing about that, and asks for nothing.
        desk.link.clear()
        desk.link.report?(.bluetooth(.off))
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))
        XCTAssertEqual(desk.link.asked, [])
        desk.link.report?(.bluetooth(.unknown))
        desk.link.report?(.bluetooth(.on))
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.link.report?(.up)
        desk.answer(firmware: "2.3.14")
        XCTAssertEqual(desk.model.radio, .failed(.firmwareTooOld))

        // After the update the user tries again.
        desk.link.clear()
        desk.model.tryAgain()
        XCTAssertEqual(desk.link.asked, [.connect(radioId)])
        desk.connect()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    func testARadioThatDoesNotAnswerIsConnectedAnew() {
        let desk = Desk(saved: saved)
        desk.link.report?(.up)
        desk.link.clear()
        desk.waker.advance(by: MeshClient.handshakeSilence)
        XCTAssertEqual(desk.link.asked, [.restart])
        XCTAssertEqual(desk.model.radio, .connecting)
        desk.link.report?(.up)
        desk.answer()
        XCTAssertEqual(desk.model.radio.localNode, annId)
    }

    // MARK: Settings

    func testTheSetupIsDoneOnce() {
        let desk = Desk()
        XCTAssertFalse(desk.model.isOnboarded)
        desk.model.finishSetup()
        XCTAssertTrue(desk.model.isOnboarded)
        XCTAssertTrue(desk.settings.isOnboarded)

        let next = Desk(settings: desk.settings)
        XCTAssertTrue(next.model.isOnboarded)
    }

    func testTheChannelIsChosenAndKept() {
        let desk = Desk()
        desk.connect()
        XCTAssertEqual(desk.model.channelIndex, 0)
        desk.model.useChannel(1)
        XCTAssertEqual(desk.model.channelIndex, 1)
        XCTAssertEqual(desk.settings.channel, 1)
        XCTAssertEqual(desk.model.channel, RadioChannel(index: 1, name: "friends", isPrimary: false))
        desk.link.clear()
        desk.model.send("to my friends")
        XCTAssertEqual(desk.link.packets.first?.channel, 1)
        // A channel that no radio has is not one to choose.
        desk.model.useChannel(8)
        desk.model.useChannel(-1)
        XCTAssertEqual(desk.model.channelIndex, 1)

        let next = Desk(settings: desk.settings)
        XCTAssertEqual(next.model.channelIndex, 1)
        // The radio may not have told of the channel, which is still the one in use.
        desk.model.useChannel(5)
        XCTAssertNil(desk.model.channel)
        XCTAssertEqual(desk.model.channelIndex, 5)
        // Settings that make no sense do not stop the app.
        desk.settings.channel = 99
        XCTAssertEqual(Desk(settings: desk.settings).model.channelIndex, MeshClient.maxChannelIndex)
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
        XCTAssertEqual(desk.model.feed.map(\.id), ["m1", "m2"])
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
        desk.link.clear()
        desk.model.send("just between us")
        XCTAssertEqual(desk.link.packets.first?.to, bobId.raw)
        XCTAssertEqual(desk.model.messages.last?.to, bobId)
        desk.feed(desk.routing(0, from: bobId, for: desk.link.packets[0].id))
        XCTAssertEqual(desk.model.messages.last?.delivery, .received)

        XCTAssertEqual(desk.model.audience, "Only Bob hears you.")
        XCTAssertEqual(desk.model.name(of: bobId), "Bob")
        XCTAssertEqual(desk.model.name(of: carolId), "!22222222")
        desk.model.talk(to: nil)
        XCTAssertNil(desk.model.target)
        XCTAssertEqual(desk.model.audience, "Everyone on Primary channel hears you.")
        desk.model.useChannel(1)
        XCTAssertEqual(desk.model.channelName, "friends")
        XCTAssertEqual(desk.model.audience, "Everyone on friends hears you.")
    }

    func testANodeWhoseKeyTheRadioLacksIsSaidSo() {
        let desk = Desk()
        desk.connect(bobHasKey: false)
        desk.model.talk(to: bobId)
        XCTAssertEqual(desk.model.privacy, .noKey)
        XCTAssertEqual(desk.model.audience, "Your radio does not know the key of Bob yet.")
        desk.model.talk(to: nil)
        XCTAssertNil(desk.model.privacy)
    }

    func testARadioOfALicensedAmateurEncryptsNothing() {
        let desk = Desk()
        desk.connect(isLicensed: true, bobHasKey: false)
        XCTAssertTrue(desk.model.isLicensed)
        desk.model.talk(to: bobId)
        XCTAssertEqual(desk.model.privacy, .open)
    }

    // MARK: The talk button

    func testTheButtonWaitsForTheRadioAndThenLeadsToTheKeyboard() {
        let desk = Desk()
        XCTAssertEqual(desk.model.talkMode, .waiting)
        desk.connect()
        // This version does not listen.
        XCTAssertFalse(desk.model.canListen)
        XCTAssertFalse(desk.model.canSpeak)
        XCTAssertEqual(desk.model.talkMode, .noMicrophone)
        // Holding the button of a phone that does not listen is not listening.
        desk.model.setTalking(true)
        XCTAssertFalse(desk.model.sound.isListening)
        desk.model.setTalking(false)
        desk.model.setHandsFree(true)
        XCTAssertFalse(desk.model.sound.isListening)
        desk.model.setHandsFree(false)
        XCTAssertEqual(desk.model.talk, TalkState())

        desk.feed(desk.text("hello", from: bobId))
        desk.model.speakAgain(desk.model.messages[0].id)
        XCTAssertNil(desk.model.sound.speaking)
        XCTAssertTrue(desk.model.voices.isEmpty)
        desk.link.report?(.down)
        XCTAssertEqual(desk.model.talkMode, .waiting)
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
        desk.link.report?(.found(Desk.radio))
        XCTAssertTrue(changed())
        desk.model.tryOut(desk.model.found[0])
        XCTAssertTrue(changed())
        desk.link.report?(.up)
        desk.answer()
        XCTAssertTrue(changed())
        desk.model.endTrial()
        XCTAssertTrue(changed())
        desk.feed(desk.text("hello", from: bobId))
        XCTAssertTrue(changed())
        desk.model.send("hi")
        XCTAssertTrue(changed())
        desk.model.talk(to: bobId)
        XCTAssertTrue(changed())
        desk.model.useChannel(1)
        XCTAssertTrue(changed())
        desk.model.finishSetup()
        XCTAssertTrue(changed())
        desk.link.report?(.bluetooth(.off))
        XCTAssertTrue(changed())
        desk.model.tryAgain()
        XCTAssertTrue(changed())
        // Bluetooth is off, so trying another radio fails at once, which is news as well.
        desk.model.tryOut(other)
        XCTAssertTrue(changed())
        desk.model.endTrial()
        XCTAssertTrue(changed())
    }
}
