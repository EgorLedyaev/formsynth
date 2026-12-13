import { useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type { HealthResponse, UserOut } from "../api/types";
import { formatComputeBackend } from "../components/StatusBadges";

interface LoginPageProps {
  health: HealthResponse | null;
  sessionWarning?: string | null;
  onRetrySession?: () => Promise<void>;
  onLoginSuccess: (user: UserOut) => void;
}

export function LoginPage({
  health,
  sessionWarning = null,
  onRetrySession,
  onLoginSuccess,
}: LoginPageProps) {
  const [email, setEmail] = useState<string>("");
  const [password, setPassword] = useState<string>("");
  const [tenantSlug, setTenantSlug] = useState<string>("");
  const [showTenantField, setShowTenantField] = useState<boolean>(false);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [retryingSession, setRetryingSession] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      setErrorMessage("Укажите почту и пароль.");
      return;
    }

    setSubmitting(true);
    try {
      const trimmedTenant = tenantSlug.trim();
      const response = await apiClient.login({
        email: trimmedEmail,
        password,
        tenant_slug: trimmedTenant.length > 0 ? trimmedTenant : null,
      });
      onLoginSuccess(response.user);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось выполнить вход. Проверьте доступность сервера.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="login-viewport">
      <div className="login-box">
        <div className="login-brand">
          <span className="brand-mark" aria-hidden="true">
            ФС
          </span>
          <span className="brand-name">ФормСинтез</span>
        </div>

        <h1 className="login-title">Вход в ФормСинтез</h1>

        {sessionWarning !== null && (
          <div className="banner banner-warn" role="status" style={{ marginBottom: 12 }}>
            <span>{sessionWarning}</span>
            {onRetrySession !== undefined && (
              <button
                type="button"
                className="btn-secondary btn-xs"
                disabled={retryingSession}
                onClick={() => {
                  setRetryingSession(true);
                  void onRetrySession().finally(() => setRetryingSession(false));
                }}
              >
                {retryingSession ? "Проверка…" : "Повторить"}
              </button>
            )}
          </div>
        )}

        {errorMessage !== null && (
          <div className="banner banner-err" role="alert" style={{ marginBottom: 12 }}>
            <span>{errorMessage}</span>
          </div>
        )}

        <form className="login-form" onSubmit={(e) => void handleSubmit(e)}>
          <div className="field">
            <label htmlFor="login-email" className="field-label">
              Электронная почта
            </label>
            <input
              id="login-email"
              type="email"
              className="input"
              autoComplete="username"
              placeholder="name@company.ru"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              disabled={submitting}
              required
            />
          </div>

          <div className="field">
            <label htmlFor="login-password" className="field-label">
              Пароль
            </label>
            <input
              id="login-password"
              type="password"
              className="input"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={submitting}
              required
            />
          </div>

          {showTenantField ? (
            <div className="field">
              <label htmlFor="login-tenant" className="field-label">
                Код организации (необязательно)
              </label>
              <input
                id="login-tenant"
                type="text"
                className="input mono"
                placeholder="например, lab-a"
                value={tenantSlug}
                onChange={(e) => setTenantSlug(e.target.value)}
                disabled={submitting}
              />
            </div>
          ) : (
            <button
              type="button"
              className="btn-ghost btn-xs"
              style={{ alignSelf: "flex-start", paddingLeft: 0 }}
              onClick={() => setShowTenantField(true)}
            >
              Указать организацию
            </button>
          )}

          <button
            type="submit"
            className="btn-primary login-submit"
            disabled={submitting}
          >
            {submitting ? "Вход…" : "Войти"}
          </button>
        </form>

        <div className="login-footer">
          <span className="inline-row" style={{ gap: 6 }}>
            <span
              className={`status-dot-inline ${
                health?.status === "ok" ? "is-ok" : "is-warn"
              }`}
              aria-hidden="true"
            />
            {health?.status === "ok" ? "Сервер доступен" : "Нет связи с сервером"}
          </span>
          <span>{formatComputeBackend(health?.compute_backend)}</span>
        </div>
      </div>
    </div>
  );
}
