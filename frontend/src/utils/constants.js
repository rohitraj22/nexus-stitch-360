import {
  Globe, Smartphone, Headset, Store, User, Mail, Phone, Fingerprint, Cookie, CreditCard, Network,
} from 'lucide-react';

// Categorical slots, fixed order (validated for colour-vision deficiency on a white surface).
export const SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'];

// Single-series charts and the sequential default.
export const PRIMARY = '#257de0';

// Diverging poles for signed contributions (SHAP): red raises churn risk, blue lowers it.
export const RAISES = '#ec4647';
export const LOWERS = '#257de0';

export const INK = { primary: '#0f172a', secondary: '#64748b', grid: '#e7e7e7', axis: '#c2c2c2' };

export const CHANNELS = {
  app: { label: 'Mobile app', color: SERIES[0], Icon: Smartphone },
  web: { label: 'Web', color: SERIES[1], Icon: Globe },
  call_center: { label: 'Call center', color: SERIES[2], Icon: Headset },
  in_person: { label: 'In person', color: SERIES[3], Icon: Store },
};
export const CHANNEL_ORDER = ['app', 'web', 'call_center', 'in_person'];

export function channelMeta(ch) {
  return CHANNELS[ch] || { label: ch || 'Unknown', color: INK.secondary, Icon: Globe };
}

// Identifier node types used by the identity graph (backend ID_TYPES order).
export const ID_TYPES = {
  cust: { label: 'Customer ID', color: SERIES[0], Icon: User },
  email: { label: 'Email', color: SERIES[1], Icon: Mail },
  phone: { label: 'Phone', color: SERIES[2], Icon: Phone },
  device: { label: 'Device', color: SERIES[3], Icon: Fingerprint },
  cookie: { label: 'Cookie', color: SERIES[4], Icon: Cookie },
  cardname: { label: 'Card + name', color: SERIES[5], Icon: CreditCard },
  ip: { label: 'IP address', color: SERIES[6], Icon: Network },
};

// Timeline events carry raw identifier fields; map them onto graph node types.
export const IDENTIFIER_FIELDS = {
  cust_id: 'cust', email: 'email', phone: 'phone', device_id: 'device', cookie_id: 'cookie',
  card_last4: 'cardname', name: 'cardname', ip: 'ip',
};

export function idTypeMeta(t) {
  return ID_TYPES[t] || { label: t || 'Identifier', color: INK.secondary, Icon: Fingerprint };
}

// Reserved status colours; always shown together with a text label.
export const RISK = {
  CRITICAL: { label: 'Critical', color: '#dc3c3d', badge: 'badge-red' },
  HIGH: { label: 'High', color: '#f18a59', badge: 'badge-orange' },
  MODERATE: { label: 'Moderate', color: '#fbb315', badge: 'badge-amber' },
  LOW: { label: 'Low', color: '#0aac23', badge: 'badge-green' },
};
export const RISK_ORDER = ['CRITICAL', 'HIGH', 'MODERATE', 'LOW'];
export const TIERS = ['Classic', 'Gold', 'Platinum', 'Elite'];

export const SORTS = [
  { id: 'risk', label: 'Highest churn risk' },
  { id: 'friction', label: 'Highest friction' },
  { id: 'spend', label: 'Annual spend' },
  { id: 'tenure', label: 'Tenure' },
  { id: 'name', label: 'Name (A–Z)' },
  { id: 'id', label: 'Customer ID' },
];

export const RESOLUTION_BADGE = {
  resolved: 'badge-green',
  failed: 'badge-red',
  pending: 'badge-gray',
  abandoned: 'badge-orange',
};

// Suggested event types for the live-event form, per channel (free text is also accepted).
export const EVENT_TYPES = {
  app: ['app_open', 'balance_view', 'payment_attempt', 'payment_error', 'biometric_failure', 'app_crash', 'card_declined', 'issue_resolved_in_app'],
  web: ['page_view', 'login', 'login_failure', 'form_submit', 'form_error', 'checkout_error', 'session_timeout', 'self_service_complete'],
  call_center: ['ivr_entry', 'agent_connected', 'hold', 'transfer', 'long_hold', 'transfer_loop', 'call_dropped', 'call_resolved'],
  in_person: ['desk_visit', 'id_verification', 'document_dropoff', 'document_rejected', 'system_unavailable', 'service_complete', 'card_issued'],
};
export const SENTIMENTS = ['satisfied', 'neutral', 'confused', 'frustrated', 'angry'];
export const RESOLUTIONS = ['pending', 'failed', 'resolved'];
