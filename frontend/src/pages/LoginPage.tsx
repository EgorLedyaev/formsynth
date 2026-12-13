import { useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type { HealthResponse, UserOut } from "../api/types";
import { ComputeBackendBadge } from "../components/StatusBadges";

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
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [retryingSession, setRetryingSession] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      setErrorMessage("Укажите корпоративную почту и пароль.");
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
        setErrorMessage("Не удалось выполнить вход. Проверьте доступность API.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="login-page">
      <div className="login-card">
        <div className="login-brand">
          <span className="rail-brand-mark" aria-hidden="true">
            FS
          </span>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16 }}>ФормСинтез</div>
            <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              FormSynth Industrial R&amp;D Platform
            </div>
          </div>
        </div>

        <h1 className="login-heading">Вход в лабораторный контур</h1>
        <p className="login-desc">
          Авторизация с изоляцией данных по тенанту (PostgreSQL RLS).
        </p>

        {sessionWarning !== null && (
          <div className="alert alert-warn" role="status" style={{ marginBottom: 14 }}>
            <span>{sessionWarning}</span>
            {onRetrySession !== undefined && (
              <button
                type="button"
                className="btn btn-sm"
                disabled={retryingSession}
                onClick={() => {
                  setRetryingSession(true);
                  void onRetrySession().finally(() => setRetryingSession(false));
                }}
              >
                {retryingSession ? "Проверка..." : "Повторить"}
              </button>
            )}
          </div>
        )}

        {errorMessage !== null && (
          <div className="alert alert-err" role="alert" style={{ marginBottom: 14 }}>
            <span>{errorMessage}</span>
          </div>
        )}

        <form className="login-form" onSubmit={(e) => void handleSubmit(e)} noValidate>
          <div className="field">
            <label htmlFor="login-email" className="field-label">
              Электронная почта
            </label>
            <input
              id="login-email"
              type="email"
              className="input"
              autoComplete="username"
              placeholder="technologist@plant.ru"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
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
              required
            />
          </div>

          <div className="field">
            <label htmlFor="login-tenant" className="field-label">
              Идентификатор предприятия (tenant_slug, опционально)
            </label>
            <input
              id="login-tenant"
              type="text"
              className="input mono"
              placeholder="например, polyplast-rd"
              value={tenantSlug}
              onChange={(e) => setTenantSlug(e.target.value)}
            />
            <span className="field-hint">
              Оставьте пустым, если почта привязана к одному предприятию.
            </span>
          </div>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={submitting}
            aria-busy={submitting}
            style={{ width: "100%", padding: "9px 14px", marginTop: 4 }}
          >
            {submitting ? "Выполняется вход..." : "Войти в систему"}
          </button>
        </form>

        <div
          className="split-row"
          style={{
            marginTop: 18,
            paddingTop: 14,
            borderTop: "1px solid var(--border-subtle)",
            fontSize: 12,
            color: "var(--ink-muted)",
          }}
        >
          <span>Контур вычислений</span>
          <ComputeBackendBadge mode={health?.compute_backend ?? null} />
        </div>
      </div>
    </div>
  );
}
