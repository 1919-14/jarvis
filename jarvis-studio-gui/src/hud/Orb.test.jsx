import { act, create } from "react-test-renderer";
import { expect, it, vi } from "vitest";
import Orb from "./Orb";

it("is a calm figure with the status class and a decorative face", async () => {
  let view;
  await act(async () => {
    view = create(<Orb status="speaking" />);
  });
  const figure = view.root.find((n) => n.type === "span" && n.props.role === "img");
  expect(figure.props["aria-label"]).toBe("JARVIS");
  expect(figure.props.className).toBe("orb orb--speaking");
  expect(figure.findAll((n) => n.props.className === "orb-mouth-open")).toHaveLength(1);
  expect(figure.findAll((n) => n.props.className === "orb-nose")).toHaveLength(1);
});

it("is silent when decorative", async () => {
  let view;
  await act(async () => {
    view = create(<Orb status="listening" decorative />);
  });
  const figure = view.root.find((n) => n.type === "span" && n.props.className === "orb orb--listening");
  expect(figure.props["aria-hidden"]).toBe("true");
  expect(figure.props.role).toBeUndefined();
  expect(figure.props["aria-label"]).toBeUndefined();
});

it("is the talk button when given onClick", async () => {
  const onClick = vi.fn();
  let view;
  await act(async () => {
    view = create(<Orb status="idle" label="Talk" onClick={onClick} />);
  });
  const button = view.root.findByType("button");
  expect(button.props["aria-label"]).toBe("Talk");
  expect(button.props.title).toBe("Talk");
  await act(async () => button.props.onClick());
  expect(onClick).toHaveBeenCalledOnce();
});

it("draws a dot marker for the name and thinking rows", async () => {
  let view;
  await act(async () => {
    view = create(<Orb variant="dot" status="thinking" />);
  });
  const dot = view.root.find((n) => n.type === "span" && n.props.className.includes("orb--dot"));
  expect(dot.props["aria-hidden"]).toBe("true");
  expect(dot.children).toHaveLength(0);
});
