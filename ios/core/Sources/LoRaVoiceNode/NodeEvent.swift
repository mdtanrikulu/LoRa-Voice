import LoRaVoiceProtocol
import LoRaVoiceRadio

/// Something that happened, for ``VoiceNode/handle(_:nowMillis:)``.
public enum NodeEvent: Equatable, Sendable {
    // MARK: The radio

    /// The connection to the radio changed. Also the first news of it.
    case radio(RadioState)

    /// A message arrived. Messages that waited in the radio may overtake the news that it is connected, so the
    /// state of the radio at this moment comes along.
    case received(MeshMessage, radio: RadioState)

    /// The radio took the text of ``NodeEffect/sendText(id:text:to:)``.
    case textTaken(id: Int)

    /// The radio is not connected, or refused the text at once.
    case textRefused(id: Int)

    /// The first news of a text that the radio took.
    case delivery(id: Int, DeliveryOutcome)

    /// The node that a text was for confirmed it itself. That can be later than the first news, when that was
    /// that another node passed the text on, and it may never happen.
    case receiverConfirmed(id: Int)

    // MARK: The user

    /// What the user shares of their voice. Nothing, until this says otherwise.
    case sharedVoice(SharedVoice)

    /// The user holds the talk button down, or lets it go. Holding it cuts off a message that is being spoken,
    /// since the phone cannot listen while it speaks. Letting it go sends what was said.
    case talking(Bool)

    /// Keeps the microphone on without the button, or ends that.
    case handsFree(Bool)

    /// Neither listens nor starts to speak while paused, so that the user can record something else.
    case paused(Bool)

    /// From now on the user talks to this node alone, or to everyone on the channel again if it is nil. A sentence
    /// that they have begun still goes to whom they began it for.
    case talkTo(NodeId?)

    /// Sends text to whom the user talks to, in as many messages as it needs.
    case send(String)

    /// Speaks a message of somebody else once more, before the ones that wait.
    case speakAgain(id: Int)

    // MARK: The ear

    /// The microphone went on or off.
    case microphone(isOn: Bool)

    case heard(HeardSpeech)

    /// Listening ended, which it does not do by itself. The node asks for it again after a while.
    case listeningEnded(ListeningEnd)

    // MARK: The mouth

    /// The phone has what it needs to speak, or no longer: the model of the voices can arrive and go while the
    /// node runs. Until this says otherwise it has it, unless it cannot speak at all. Without it the node is a
    /// text-only node, as on a phone that cannot speak.
    case mouth(isReady: Bool)

    /// What became of ``NodeEffect/speak(utterance:text:voice:)``. Not needed after
    /// ``NodeEffect/stopSpeaking(utterance:)``, and ignored then.
    case spoken(utterance: Int, SpeechResult)

    // MARK: Time

    /// The time of ``VoiceNode/wakeAt`` has come.
    case wake
}

public enum ListeningEnd: Equatable, Sendable {
    /// The model that recognises speech in the language of the settings is not on this phone.
    case modelMissing

    /// Listening is not possible now. Another app may have taken the microphone for a moment.
    case failed
}

public enum SpeechResult: Equatable, Sendable {
    /// The message has been heard.
    case finished

    /// The phone may not make sound now, for example during a call. Nothing, or not all, was heard.
    case blocked

    /// Speaking does not work.
    case failed
}

/// Something for whoever runs the node to do.
public enum NodeEffect: Equatable, Sendable {
    /// Hand a text of at most 200 UTF-8 bytes to the radio, for everyone on the channel or for one node alone, and
    /// report ``NodeEvent/textTaken(id:)`` or ``NodeEvent/textRefused(id:)``, and what becomes of it later. The
    /// node asks for one text at a time, so they keep their order.
    case sendText(id: Int, text: String, to: NodeId?)

    /// Send a control packet to one node. A refused packet counts as sent and unanswered (section 2 of the
    /// specification), so there is nothing to report.
    case sendControl(to: NodeId, packet: ControlPacket)

    /// Begin to listen and keep at it, with the microphone in use only while it is wanted. Report when it goes on
    /// and off, what is heard, and the end if listening fails. When the microphone is no longer wanted, what was
    /// said so far is completed: every ``HeardSpeech/partial(_:)`` is followed by a ``HeardSpeech/final(_:)``.
    /// Nothing that was recorded while the phone was speaking may be reported.
    case listen(microphoneWanted: Bool)

    /// The microphone is wanted from now on, or no longer.
    case wantMicrophone(Bool)

    /// Speak prepared text in this voice and report ``NodeEvent/spoken(utterance:_:)`` when it has been heard.
    case speak(utterance: Int, text: String, voice: VoiceProfile)

    /// Stop speaking this at once.
    case stopSpeaking(utterance: Int)
}
