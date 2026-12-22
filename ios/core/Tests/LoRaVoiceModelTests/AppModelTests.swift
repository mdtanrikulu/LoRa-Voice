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

    func testTheButtonWaitsForTheRadioAndThenAsksForTheMicrophone() {
        let desk = Desk(microphone: .notAsked)
        XCTAssertEqual(desk.model.talkMode, .waiting)
        desk.connect()
        XCTAssertEqual(desk.model.microphone, .notAsked)
        XCTAssertFalse(desk.model.canListen)
        XCTAssertFalse(desk.model.canSpeak)
        XCTAssertEqual(desk.model.talkMode, .noMicrophone)
        // Nothing is asked of the microphone or of the speech recognition before the user allows it.
        XCTAssertEqual(desk.ear.asked, [])
        XCTAssertNil(desk.model.sound.problem)

        desk.model.allowMicrophone()
        XCTAssertEqual(desk.ear.asked, [.access])
        desk.ear.clear()
        let before = desk.changes
        desk.ear.answer(.allowed)
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertTrue(desk.model.canListen)
        XCTAssertEqual(desk.model.talkMode, .idle)
        // The speech recognition is loaded at once, so that the microphone can go on without a wait.
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: false)])
        // The user is asked once.
        desk.model.allowMicrophone()
        XCTAssertEqual(desk.ear.asked.count, 1)

        desk.feed(desk.text("hello", from: bobId))
        desk.model.speakAgain(desk.model.messages[0].id)
        XCTAssertNil(desk.model.sound.speaking)
        XCTAssertTrue(desk.model.voices.isEmpty)
        desk.link.report?(.down)
        XCTAssertEqual(desk.model.talkMode, .waiting)
    }

    func testAUserWhoRefusesTheMicrophoneCanStillType() {
        let desk = Desk(microphone: .notAsked)
        desk.connect()
        desk.model.allowMicrophone()
        desk.ear.answer(.refused)
        XCTAssertEqual(desk.model.microphone, .refused)
        XCTAssertEqual(desk.model.talkMode, .noMicrophone)
        // The phone does not ask twice, so neither does the app.
        desk.ear.clear()
        desk.model.allowMicrophone()
        XCTAssertEqual(desk.ear.asked, [])
        desk.link.clear()
        desk.model.send("typed")
        XCTAssertEqual(desk.link.packets.first?.decoded?.payload, Array("typed".utf8))

        // An app that starts after the user said no knows it without asking.
        let later = Desk(microphone: .refused)
        later.connect()
        XCTAssertEqual(later.model.talkMode, .noMicrophone)
        XCTAssertEqual(later.ear.asked, [])
    }

    // MARK: Listening

    func testWhatTheUserSaysWhileTheyHoldTheButtonIsSent() {
        let desk = Desk()
        desk.connect()
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: false)])
        XCTAssertEqual(desk.model.talkMode, .idle)
        desk.ear.clear()
        desk.link.clear()

        desk.model.setTalking(true)
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(true)])
        XCTAssertEqual(desk.model.talkMode, .held)
        // The microphone is on when the ear says so, and not before.
        XCTAssertFalse(desk.model.sound.isListening)
        desk.ear.report?(.microphone(isOn: true))
        XCTAssertTrue(desk.model.sound.isListening)
        desk.ear.report?(.heard(.partial("hello ov")))
        XCTAssertEqual(desk.model.sound.heard, "hello ov")
        XCTAssertEqual(desk.link.packets.count, 0)

        desk.model.setTalking(false)
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(true), .wantMicrophone(false)])
        desk.ear.report?(.heard(.final("hello over the hills")))
        desk.ear.report?(.microphone(isOn: false))
        XCTAssertNil(desk.model.sound.heard)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertEqual(desk.link.packets.first?.decoded?.payload, Array("hello over the hills".utf8))
        XCTAssertEqual(desk.model.messages.map(\.text), ["hello over the hills"])
        XCTAssertEqual(desk.model.talkMode, .idle)

        // With the microphone locked on, the button is not needed.
        desk.model.setHandsFree(true)
        XCTAssertEqual(desk.ear.asked.last, .wantMicrophone(true))
        XCTAssertEqual(desk.model.talkMode, .handsFree)
        desk.model.setHandsFree(false)
        XCTAssertEqual(desk.ear.asked.last, .wantMicrophone(false))
    }

    func testAButtonIsNotHeldOnAScreenThatIsGoneAndWhatIsLockedStays() {
        let desk = Desk()
        desk.connect()
        desk.model.setTalking(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.report?(.heard(.partial("on my")))
        desk.ear.clear()

        desk.model.setOnScreen(false)
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(false)])
        XCTAssertEqual(desk.model.talk, TalkState())
        desk.model.setOnScreen(true)
        // Coming back does not press the button again.
        XCTAssertEqual(desk.ear.asked, [.wantMicrophone(false)])

        desk.ear.report?(.heard(.final("on my way")))
        desk.ear.report?(.microphone(isOn: false))
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.clear()
        desk.model.setOnScreen(false)
        // The app goes on without its screen.
        XCTAssertTrue(desk.ear.asked.isEmpty)
        XCTAssertEqual(desk.model.talkMode, .handsFree)
        XCTAssertTrue(desk.model.sound.isListening)
        desk.model.setOnScreen(true)
        XCTAssertTrue(desk.ear.asked.isEmpty)
    }

    func testTheEarIsAskedOnceAndForTheModelOfTheLanguage() {
        let settings = FakeSettings()
        settings.language = "de"
        let desk = Desk(settings: settings, installed: ["en", "de"])
        desk.connect()
        desk.feed(desk.text("hello", from: bobId))
        desk.model.send("and back")
        let directory = desk.shelf.directory(of: Desk.hearing[1])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-de", directory, microphoneWanted: false)])
    }

    func testWithoutTheModelOfTheLanguageTheAppSaysSoAndLooksAgain() {
        let desk = Desk(installed: ["de"])
        desk.connect()
        // The ear is not bothered with a model that is not there.
        XCTAssertEqual(desk.ear.asked, [])
        XCTAssertEqual(desk.model.sound.problem, .hearingModelMissing)
        XCTAssertFalse(desk.model.hasModels)
        XCTAssertEqual(desk.model.talkMode, .idle)
        desk.waker.advance(by: 3 * VoiceNode.retryListening)
        XCTAssertEqual(desk.ear.asked, [])
        XCTAssertEqual(desk.model.sound.problem, .hearingModelMissing)

        // The model arrives. The screen stops asking for it at once, and the ear listens a moment later.
        desk.shelf.installed.insert("hearing-en")
        desk.shelf.report?(.idle)
        XCTAssertTrue(desk.model.hasModels)
        XCTAssertNil(desk.model.sound.problem)
        // Nothing but the station has the ear listen.
        desk.ear.answer(.allowed)
        XCTAssertEqual(desk.ear.asked, [])
        desk.waker.advance(by: VoiceNode.retryListening)
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: false)])
    }

    func testAnEarThatFailsIsAskedAgainAfterAWhile() {
        let desk = Desk()
        desk.connect()
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.report?(.heard(.partial("hel")))
        desk.ear.clear()
        desk.link.clear()

        desk.ear.report?(.failed)
        XCTAssertEqual(desk.model.sound.problem, .listeningFailed)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertNil(desk.model.sound.heard)
        // An ear that failed has stopped, and what it still says is from before.
        desk.ear.report?(.heard(.final("hello")))
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.report?(.failed)
        XCTAssertEqual(desk.link.packets.count, 0)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertEqual(desk.ear.asked, [])

        desk.waker.advance(by: VoiceNode.retryListening - 1)
        XCTAssertEqual(desk.ear.asked, [])
        desk.waker.advance(by: 1)
        // The microphone is still locked on, so the ear begins with it.
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: true)])
        desk.ear.report?(.microphone(isOn: true))
        XCTAssertNil(desk.model.sound.problem)
        XCTAssertTrue(desk.model.sound.isListening)
    }

    func testAnEarThatWasNotAskedIsNotBelieved() {
        // The station wants to listen, and the user has not allowed the microphone yet.
        let desk = Desk(microphone: .notAsked)
        desk.connect()
        desk.link.clear()
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.report?(.heard(.final("hello")))
        desk.ear.report?(.failed)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertEqual(desk.link.packets.count, 0)
        XCTAssertNil(desk.model.sound.problem)
        // The microphone is not switched on behind the back of somebody who was not asked.
        desk.model.setHandsFree(true)
        XCTAssertEqual(desk.ear.asked, [])
        // What the station wanted still stands, the microphone included.
        desk.ear.answer(.allowed)
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: true)])
    }

    func testTheEarIsAskedOnlyWhenTheStationWantsIt() {
        let desk = Desk()
        desk.connect()
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.clear()
        // It listens already. Being allowed once more changes nothing.
        desk.ear.answer(.allowed)
        XCTAssertEqual(desk.ear.asked, [])

        // After a failure the station waits before it asks again, and so does the app.
        desk.ear.report?(.failed)
        desk.ear.answer(.allowed)
        XCTAssertEqual(desk.ear.asked, [])
        // Meanwhile the user unlocks the microphone. The ear hears of it when it is asked again.
        desk.model.setHandsFree(false)
        XCTAssertEqual(desk.ear.asked, [])
        desk.waker.advance(by: VoiceNode.retryListening)
        let directory = desk.shelf.directory(of: Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.listen("hearing-en", directory, microphoneWanted: false)])
    }

    func testWhatTheStationWantedIsDoneOnceTheMicrophoneIsAllowed() {
        // The model is missing as well: the user is told when they have allowed the microphone, not before.
        let desk = Desk(microphone: .notAsked, installed: [])
        desk.connect()
        desk.waker.advance(by: 3 * VoiceNode.retryListening)
        XCTAssertNil(desk.model.sound.problem)
        desk.ear.answer(.allowed)
        XCTAssertEqual(desk.model.sound.problem, .hearingModelMissing)
        XCTAssertEqual(desk.ear.asked, [])
    }

    // MARK: The language and the models

    func testTheLanguageBeginsAsThatOfThePhoneAndIsKept() {
        XCTAssertEqual(Desk().model.language, "en")
        XCTAssertEqual(Desk(phoneLanguages: ["fr-FR", "de-CH", "en-GB"]).model.language, "de")
        XCTAssertEqual(Desk(phoneLanguages: ["ja"]).model.language, "ja")
        XCTAssertEqual(Desk(phoneLanguages: ["fr-FR"]).model.language, "en")
        // What the user chose counts for more than the phone, unless the app has no model for it any more.
        let settings = FakeSettings()
        settings.language = "ja"
        XCTAssertEqual(Desk(settings: settings, phoneLanguages: ["de"]).model.language, "ja")
        settings.language = "xx"
        XCTAssertEqual(Desk(settings: settings, phoneLanguages: ["de"]).model.language, "de")

        let desk = Desk(installed: ["en", "ja"])
        XCTAssertEqual(desk.model.hearingModels.map(\.language), ["en", "de", "ja"])
        XCTAssertEqual(desk.model.models.map(\.isInstalled), [true, false, true])
        XCTAssertEqual(desk.model.models.map(\.id), ["hearing-en", "hearing-de", "hearing-ja"])
        XCTAssertEqual(desk.model.hearing, ModelStatus(model: Desk.hearing[0], isInstalled: true))
        XCTAssertEqual(desk.model.missingModels.map(\.name), [])
        let before = desk.changes
        desk.model.setLanguage("de")
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertEqual(desk.model.language, "de")
        XCTAssertEqual(desk.settings.language, "de")
        XCTAssertEqual(desk.model.hearing, ModelStatus(model: Desk.hearing[1], isInstalled: false))
        XCTAssertEqual(desk.model.missingModels.map(\.name), ["hearing-de"])
        XCTAssertFalse(desk.model.hasModels)
        // A language that the app has no model for is not one to choose.
        desk.model.setLanguage("xx")
        XCTAssertEqual(desk.model.language, "de")
        XCTAssertEqual(desk.settings.language, "de")
        // Nothing listens yet, so the ear has nothing to change.
        XCTAssertEqual(desk.ear.asked, [])
    }

    func testAnotherLanguageIsListenedToWithItsOwnModel() {
        let desk = Desk(installed: ["en", "ja"])
        desk.connect()
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.report?(.heard(.partial("hello th")))
        desk.ear.clear()
        desk.link.clear()

        // Choosing the language that is chosen changes nothing.
        desk.model.setLanguage("en")
        XCTAssertEqual(desk.ear.asked, [])

        desk.model.setLanguage("ja")
        let directory = desk.shelf.directory(of: Desk.hearing[2])
        XCTAssertEqual(desk.ear.asked, [.stop, .listen("hearing-ja", directory, microphoneWanted: true)])
        // What was said so far is not lost, and the microphone is off until the ear says otherwise.
        XCTAssertEqual(desk.link.packets.first?.decoded?.payload, Array("hello th".utf8))
        XCTAssertNil(desk.model.sound.heard)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertNil(desk.model.sound.problem)
        desk.ear.report?(.microphone(isOn: true))
        XCTAssertTrue(desk.model.sound.isListening)

        // A language whose model is not there stops the ear, and the user is told why.
        desk.ear.clear()
        desk.model.setLanguage("de")
        XCTAssertEqual(desk.ear.asked, [.stop])
        XCTAssertEqual(desk.model.sound.problem, .hearingModelMissing)
        XCTAssertFalse(desk.model.sound.isListening)
        desk.ear.report?(.heard(.final("too late")))
        XCTAssertEqual(desk.link.packets.count, 1)
    }

    func testTheMissingModelIsDownloaded() {
        let desk = Desk(installed: [])
        XCTAssertEqual(desk.model.download, .idle)
        XCTAssertEqual(desk.model.missingModels.map(\.name), ["hearing-en"])
        desk.model.downloadModels()
        XCTAssertEqual(desk.shelf.asked, [.download(["hearing-en"])])
        // A second press finds the download under way.
        XCTAssertEqual(desk.model.download, .active(percent: 0, total: 1_000))
        desk.model.downloadModels()
        XCTAssertEqual(desk.shelf.asked.count, 1)

        var before = desk.changes
        desk.shelf.report?(.active(percent: 40, total: 1_000))
        XCTAssertEqual(desk.model.download, .active(percent: 40, total: 1_000))
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertFalse(desk.model.hasModels)

        desk.shelf.installed.insert("hearing-en")
        before = desk.changes
        desk.shelf.report?(.idle)
        XCTAssertGreaterThan(desk.changes, before)
        XCTAssertEqual(desk.model.download, .idle)
        XCTAssertTrue(desk.model.hasModels)
        XCTAssertEqual(desk.model.missingModels.map(\.name), [])
        // With everything there, nothing is downloaded.
        desk.model.downloadModels()
        XCTAssertEqual(desk.shelf.asked.count, 1)
        XCTAssertEqual(desk.model.download, .idle)
    }

    func testADownloadCanBeCancelledOrFailAndBeBegunAgain() {
        let desk = Desk(installed: [])
        // There is nothing to cancel yet.
        desk.model.cancelDownload()
        XCTAssertEqual(desk.shelf.asked, [])
        desk.model.downloadModels()
        desk.model.cancelDownload()
        XCTAssertEqual(desk.shelf.asked, [.download(["hearing-en"]), .cancel])
        XCTAssertEqual(desk.model.download, .idle)

        desk.model.downloadModels()
        desk.shelf.report?(.failed(.network))
        XCTAssertEqual(desk.model.download, .failed(.network))
        XCTAssertFalse(desk.model.hasModels)
        desk.model.downloadModels()
        XCTAssertEqual(desk.shelf.asked.count, 4)
        XCTAssertTrue(desk.model.download.isActive)
        // A failure may leave some of it behind, which the app looks at.
        desk.shelf.installed.insert("hearing-en")
        desk.shelf.report?(.failed(.storage))
        XCTAssertTrue(desk.model.hasModels)
    }

    func testAModelCanBeDeleted() {
        let desk = Desk(installed: ["en", "de", "ja"])
        desk.connect()
        desk.model.setHandsFree(true)
        desk.ear.report?(.microphone(isOn: true))
        desk.ear.clear()
        let before = desk.changes
        desk.model.deleteModel(Desk.hearing[1])
        XCTAssertEqual(desk.shelf.asked, [.delete("hearing-de")])
        XCTAssertEqual(desk.model.models.map(\.isInstalled), [true, false, true])
        XCTAssertGreaterThan(desk.changes, before)
        // The ear listens with another model, and goes on.
        XCTAssertEqual(desk.ear.asked, [])
        XCTAssertTrue(desk.model.sound.isListening)

        // Nothing is deleted while files arrive.
        desk.model.setLanguage("de")
        desk.model.downloadModels()
        desk.shelf.clear()
        desk.model.deleteModel(Desk.hearing[2])
        XCTAssertEqual(desk.shelf.asked, [])
        XCTAssertEqual(desk.model.models.map(\.isInstalled), [true, false, true])
        desk.model.cancelDownload()
        // The ear stopped for want of the German model, and begins again a while after English is back.
        desk.model.setLanguage("en")
        desk.waker.advance(by: VoiceNode.retryListening)
        desk.ear.report?(.microphone(isOn: true))
        XCTAssertTrue(desk.model.sound.isListening)
        desk.ear.clear()

        // Without the model that the ear listens with, it stops, and the user is told why.
        desk.model.deleteModel(Desk.hearing[0])
        XCTAssertEqual(desk.ear.asked, [.stop])
        XCTAssertFalse(desk.model.hasModels)
        XCTAssertFalse(desk.model.sound.isListening)
        XCTAssertEqual(desk.model.sound.problem, .hearingModelMissing)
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
