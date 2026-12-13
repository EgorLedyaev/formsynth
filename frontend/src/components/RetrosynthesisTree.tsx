import { useCallback, useEffect, useRef, useState } from "react";
import type { RetrosynthesisNode } from "../api/types";

interface RetrosynthesisTreeProps {
  node: RetrosynthesisNode | null;
  defaultExpanded?: boolean;
}

interface TreeNodeItemProps {
  node: RetrosynthesisNode;
  isRoot: boolean;
  isLastChild: boolean;
  expansionEpoch: number;
  forcedExpanded: boolean;
  copiedKey: string | null;
  onCopySmiles: (smiles: string, nodeKey: string) => void;
  nodePath: string;
}

function truncateSmiles(smiles: string, maxLen = 42): string {
  if (smiles.length <= maxLen) {
    return smiles;
  }
  return `${smiles.slice(0, maxLen - 1)}…`;
}

function countTreeNodes(node: RetrosynthesisNode): number {
  let count = 1;
  for (const child of node.children) {
    count += countTreeNodes(child);
  }
  return count;
}

function countInStockLeaves(node: RetrosynthesisNode): number {
  if (node.children.length === 0) {
    return node.in_stock ? 1 : 0;
  }
  let count = 0;
  for (const child of node.children) {
    count += countInStockLeaves(child);
  }
  return count;
}

function copyTextSafe(text: string): Promise<boolean> {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    return navigator.clipboard
      .writeText(text)
      .then(() => true)
      .catch(() => false);
  }
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    textarea.remove();
    return Promise.resolve(ok);
  } catch {
    return Promise.resolve(false);
  }
}

function RetrosynthesisNodeItem({
  node,
  isRoot,
  isLastChild,
  expansionEpoch,
  forcedExpanded,
  copiedKey,
  onCopySmiles,
  nodePath,
}: TreeNodeItemProps) {
  const hasChildren = node.children.length > 0;
  const [expanded, setExpanded] = useState<boolean>(forcedExpanded);

  useEffect(() => {
    setExpanded(forcedExpanded);
  }, [expansionEpoch, forcedExpanded]);

  const isCopied = copiedKey === nodePath;

  return (
    <li
      className={`retro-node-li ${isRoot ? "is-root" : ""} ${
        isLastChild ? "is-last-child" : ""
      }`}
      role="treeitem"
      aria-expanded={hasChildren ? expanded : undefined}
    >
      <div className="retro-node-row">
        {!isRoot && (
          <svg
            className="retro-branch-elbow"
            width="18"
            height="24"
            viewBox="0 0 18 24"
            aria-hidden="true"
          >
            <path
              d="M 1 0 V 12 H 17"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </svg>
        )}

        <div
          className={`retro-node-card ${
            node.in_stock ? "is-in-stock" : "is-synthesis"
          } ${isRoot ? "is-target-root" : ""}`}
        >
          <div className="retro-node-head">
            <div className="retro-node-head-left">
              {hasChildren ? (
                <button
                  type="button"
                  className="retro-toggle-btn"
                  onClick={() => setExpanded((prev) => !prev)}
                  aria-label={expanded ? "Свернуть ветвь" : "Развернуть ветвь"}
                  aria-expanded={expanded}
                >
                  <svg
                    width="12"
                    height="12"
                    viewBox="0 0 12 12"
                    aria-hidden="true"
                    className={`retro-chevron ${expanded ? "is-open" : ""}`}
                  >
                    <path
                      d="M 4 2.5 L 8 6 L 4 9.5"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.6"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </button>
              ) : (
                <span className="retro-leaf-dot" aria-hidden="true" />
              )}

              <span
                className="chip chip-mono retro-depth-chip"
                title={`Глубина в дереве ретросинтеза: ${node.depth}`}
              >
                {node.depth === 0 ? "Цель · d0" : `d${node.depth}`}
              </span>

              {node.in_stock ? (
                <span className="chip chip-pass">В каталоге</span>
              ) : (
                <span className="chip chip-warn">Синтез</span>
              )}

              {node.building_block_name !== null &&
                node.building_block_name.trim().length > 0 && (
                  <span className="retro-bb-name" title={node.building_block_name}>
                    {node.building_block_name}
                  </span>
                )}
            </div>

            {node.reaction_name !== null && node.reaction_name.trim().length > 0 && (
              <span
                className="chip chip-accent retro-rxn-badge"
                title={`Реакция расщепления: ${node.reaction_name}`}
              >
                <svg
                  width="12"
                  height="10"
                  viewBox="0 0 12 10"
                  aria-hidden="true"
                >
                  <path
                    d="M 1 3.2 H 8.5 M 1 6.8 H 8.5 M 7 1.2 L 10.5 5 L 7 8.8"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.25"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>{node.reaction_name}</span>
              </span>
            )}
          </div>

          <div className="retro-node-smiles-row">
            <button
              type="button"
              className="retro-smiles-copy-btn mono"
              title={`Нажмите, чтобы скопировать SMILES: ${node.smiles}`}
              onClick={() => onCopySmiles(node.smiles, nodePath)}
            >
              <span className="retro-smiles-text">{truncateSmiles(node.smiles)}</span>
              <span className="retro-copy-tag">
                {isCopied ? "Скопировано" : "Копировать"}
              </span>
            </button>

            {node.inchikey.trim().length > 0 && (
              <span className="retro-inchikey mono" title={`InChIKey: ${node.inchikey}`}>
                {node.inchikey}
              </span>
            )}
          </div>
        </div>
      </div>

      {hasChildren && expanded && (
        <ul className="retro-children-list" role="group">
          {node.children.map((child, index) => {
            const childPath = `${nodePath}.${index}`;
            return (
              <RetrosynthesisNodeItem
                key={`${child.inchikey || child.smiles}-${index}`}
                node={child}
                isRoot={false}
                isLastChild={index === node.children.length - 1}
                expansionEpoch={expansionEpoch}
                forcedExpanded={forcedExpanded}
                copiedKey={copiedKey}
                onCopySmiles={onCopySmiles}
                nodePath={childPath}
              />
            );
          })}
        </ul>
      )}
    </li>
  );
}

export function RetrosynthesisTree({
  node,
  defaultExpanded = true,
}: RetrosynthesisTreeProps) {
  const [expansionEpoch, setExpansionEpoch] = useState<number>(0);
  const [forcedExpanded, setForcedExpanded] = useState<boolean>(defaultExpanded);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopySmiles = useCallback((smiles: string, nodeKey: string): void => {
    void copyTextSafe(smiles).then((ok) => {
      if (!ok) {
        return;
      }
      setCopiedKey(nodeKey);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedKey(null);
      }, 1500);
    });
  }, []);

  if (node === null) {
    return (
      <div className="retro-tree-empty">
        Дерево ретросинтеза не построено (нет доступного разложения в пределах лимита глубины).
      </div>
    );
  }

  const totalNodes = countTreeNodes(node);
  const inStockCount = countInStockLeaves(node);
  const hasBranches = node.children.length > 0;

  return (
    <div className="retro-tree-wrap">
      <div className="retro-tree-toolbar">
        <div className="retro-tree-meta">
          <span className="mono">Узлов: {totalNodes}</span>
          <span>·</span>
          <span className="mono">Исходных блоков в каталоге: {inStockCount}</span>
        </div>

        {hasBranches && (
          <div className="inline-actions" style={{ gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setForcedExpanded(true);
                setExpansionEpoch((prev) => prev + 1);
              }}
            >
              Развернуть всё
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setForcedExpanded(false);
                setExpansionEpoch((prev) => prev + 1);
              }}
            >
              Свернуть ветви
            </button>
          </div>
        )}
      </div>

      <ul className="retro-tree-root" role="tree" aria-label="Дерево ретросинтеза">
        <RetrosynthesisNodeItem
          node={node}
          isRoot={true}
          isLastChild={true}
          expansionEpoch={expansionEpoch}
          forcedExpanded={forcedExpanded}
          copiedKey={copiedKey}
          onCopySmiles={handleCopySmiles}
          nodePath="0"
        />
      </ul>
    </div>
  );
}
