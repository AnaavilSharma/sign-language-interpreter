export function About() {
  return (
    <article className="mx-auto max-w-3xl space-y-4 p-4 leading-relaxed">
      <h1 className="text-2xl font-semibold">About Sign Language Interpreter</h1>
      <p>Sign Language Interpreter helps a deaf signer and a hearing person hold a short conversation at a help desk,
        using a laptop and webcam. It recognises a limited vocabulary of Indian Sign Language (ISL) and
        American Sign Language (ASL). It is not a universal sign language translator and does not replace
        a qualified interpreter.</p>
      <h2 className="text-xl font-semibold">Privacy</h2>
      <ul className="list-disc pl-6">
        <li>Your camera video never leaves this browser. Only hand, body and face landmark points are sent to
          the Sign Language Interpreter server, which runs on this machine.</li>
        <li>Nothing is stored during a conversation. Recordings are made only in the Recorder, with recorded
          consent, store landmark points only, and are deleted on request.</li>
        <li>Speech typed or spoken in reply is processed on this machine and not stored.</li>
      </ul>
      <h2 className="text-xl font-semibold">Limitations</h2>
      <ul className="list-disc pl-6">
        <li>Only the signs listed for each language are recognised. Similar signs can be confused; correct a
          wrong sign by clicking it.</li>
        <li>Sentences are written by a small local language model from the recognised signs. It is checked so it
          cannot add signs, but it can still word things awkwardly. Hindi output is experimental.</li>
        <li>Accuracy drops in poor light, with busy backgrounds and when hands leave the frame.</li>
        <li>Replies are shown as an animated skeleton of recorded signs; words without a sign are spelled out.</li>
      </ul>
      <h2 className="text-xl font-semibold">Credits and licences</h2>
      <p>Code: MIT. ISL signs: INCLUDE dataset (CC BY 4.0, Sridhar et al. 2020). ASL: Google Isolated Sign
        Language Recognition data (Kaggle competition rules). Landmarks: MediaPipe (Apache 2.0). Sentences:
        Qwen2.5 1.5B (Apache 2.0) via Ollama. Speech: Piper with the LJSpeech voice (public-domain data),
        faster-whisper (MIT).</p>
    </article>
  );
}
