import { useState } from "react";
import { api } from "../api";

export function Login({ role, onToken }: { role: string; onToken: (t: string) => void }) {
  const [user, setUser] = useState("");
  const [pw, setPw] = useState("");
  const [err, setErr] = useState("");
  return (
    <form className="mx-auto mt-10 max-w-sm space-y-3 p-4" onSubmit={async (e) => {
      e.preventDefault();
      try {
        const r = await api.login(user, pw);
        if (role === "admin" && r.role !== "admin") return setErr("This account is not an admin.");
        onToken(r.token);
      } catch (ex) {
        setErr((ex as Error).message);
      }
    }}>
      <h1 className="text-xl font-semibold">Log in ({role})</h1>
      <label className="block">Username
        <input className="mt-1 block w-full rounded bg-neutral-800 p-2" autoComplete="username"
          value={user} onChange={(e) => setUser(e.target.value)} />
      </label>
      <label className="block">Password
        <input type="password" className="mt-1 block w-full rounded bg-neutral-800 p-2" autoComplete="current-password"
          value={pw} onChange={(e) => setPw(e.target.value)} />
      </label>
      <button className="rounded bg-amber-500 px-4 py-2 font-semibold text-black">Log in</button>
      {err && <p role="alert" className="text-red-400">{err}</p>}
      <p className="text-xs text-neutral-400">Accounts are created on the server: python -m server.users add NAME --role {role}</p>
    </form>
  );
}
